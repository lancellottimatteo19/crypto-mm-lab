"""Order-book reconstruction from REST snapshots + depth diff streams (Binance).

The collector stores two things per market:
  - `depth`          diff messages from `<symbol>@depth@100ms`, one row per message,
                     with first_update_id (U), final_update_id (u), and for futures
                     prev_final_update_id (pu), plus the changed levels (price, new qty).
  - `depth_snapshot` full books from the REST endpoint (up to 1000 levels per side),
                     with last_update_id (L).

This module replays both, strictly in arrival order (`ts_local`), and outputs the top
N levels after every diff, with a `book_valid` flag.

Sequence rules (Binance documentation)
  spot     first diff applied after a snapshot:  U <= L+1 <= u
           every next diff:                       U == previous u + 1
  futures  first diff applied after a snapshot:  U <= L <= u
           every next diff:                       pu == previous u
A diff with u <= the last applied u is old (a copy from a second connection, or a
message older than the snapshot): it is skipped, it does not break the chain.

book_valid
  False from the start until the first snapshot is bridged; False from any sequence
  break until a later snapshot can be bridged again. While invalid, no book is output
  (prices are NaN): the program would not have known the book at that time.

Causality
  Everything is processed in ts_local order, so the book at a row's ts_local only uses
  messages that had arrived at the VPS by then. A snapshot is only usable from its own
  ts_local (when the REST answer arrived). Diffs that arrived earlier but come after the
  snapshot in the sequence are kept in a buffer and applied when the snapshot arrives.

Usage
    from raven.book import build_book, validity_summary
    book, stats = build_book("data", "binance_um", "2026-11-30 14:00", "2026-11-30 16:00")
    print(validity_summary(book), stats)
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right, insort
from collections import deque
from dataclasses import dataclass, field
from math import inf, nextafter
from pathlib import Path

import numpy as np
import pandas as pd

from . import io

DIFF_COLS = ["ts_exchange", "first_update_id", "final_update_id", "prev_final_update_id",
             "bid_px", "bid_qty", "ask_px", "ask_qty"]
SNAP_COLS = ["ts_request", "last_update_id", "bid_px", "bid_qty", "ask_px", "ask_qty"]
MAX_BUFFER = 3000          # diffs kept while waiting for a snapshot (~5 min at 100 ms)


class Side:
    """One side of the book: price -> qty, plus a sorted list of prices."""

    def __init__(self, descending: bool):
        self.qty: dict[float, float] = {}
        self.keys: list[float] = []          # sorted ascending; bids use negative prices
        self.sign = -1.0 if descending else 1.0
        self.snapshot_edge = -inf

    def set(self, px: float, qty: float) -> None:
        k = self.sign * px
        if qty == 0.0:
            if px in self.qty:
                del self.qty[px]
                i = bisect_left(self.keys, k)
                if i < len(self.keys) and self.keys[i] == k:
                    self.keys.pop(i)
        else:
            if px not in self.qty:
                insort(self.keys, k)
            self.qty[px] = qty

    def load(self, prices, qtys) -> None:
        self.qty = {p: q for p, q in zip(prices, qtys) if q > 0}
        self.keys = sorted(self.sign * p for p in self.qty)
        self.snapshot_edge = self.keys[-1] if self.keys else -inf

    def top(self, n: int):
        px = [self.sign * k for k in self.keys[:n]]
        return px, [self.qty[p] for p in px]

    def band_quantity(self, bps: float) -> float:
        """Quantity behind the touch within a band covered by the snapshot."""
        if not self.keys:
            return np.nan
        edge = self.keys[0] + abs(self.keys[0]) * bps / 10_000
        if edge > nextafter(self.snapshot_edge, inf):
            return np.nan
        stop = bisect_right(self.keys, nextafter(edge, inf), lo=1)
        return sum(self.qty[self.sign * key] for key in self.keys[1:stop])


@dataclass
class BookStats:
    diffs: int = 0
    applied: int = 0
    skipped_old: int = 0
    breaks: int = 0
    resyncs: int = 0
    snapshots: int = 0
    snapshots_unused: int = 0
    buffer_overflows: int = 0
    crossed_rows: int = 0
    break_times: list = field(default_factory=list)


def _load_streams(data_dir, venue, start, end):
    diffs = io.load(data_dir, venue, "depth", start, end, columns=DIFF_COLS).to_pandas()
    snaps = io.load(data_dir, venue, "depth_snapshot", start, end, columns=SNAP_COLS).to_pandas()
    return diffs, snaps


def build_book(data_dir: str | Path, venue: str, start=None, end=None, levels: int = 10,
               diffs: pd.DataFrame | None = None, snaps: pd.DataFrame | None = None, *,
               sample_times: np.ndarray | None = None, band_bps: float | None = None):
    """Rebuild the book of one market. Returns (DataFrame, BookStats).

    One output row per depth diff message, at its ts_local, with columns
      ts_local, ts_exchange, update_id (last applied u), book_valid,
      bid_px_1..N, bid_qty_1..N, ask_px_1..N, ask_qty_1..N  (NaN when not valid)
    `diffs` / `snaps` can be passed directly (tests); otherwise they are read with io.load.
    `sample_times` retains only the last diff known at each requested arrival time.
    `band_bps` adds quantities behind the touch where the snapshot covers the band.
    """
    if diffs is None or snaps is None:
        diffs, snaps = _load_streams(data_dir, venue, start, end)
    futures = "prev_final_update_id" in diffs and diffs["prev_final_update_id"].notna().any()

    # one event list in arrival order; snapshots first when the times are equal
    ev = pd.concat([snaps.assign(kind_=0), diffs.assign(kind_=1)], ignore_index=True)
    ev = ev.sort_values(["ts_local", "kind_"], kind="stable").reset_index(drop=True)

    bids, asks = Side(descending=True), Side(descending=False)
    st = BookStats()
    valid = False
    last_u = -1
    fresh = False            # True between a snapshot and the first diff applied after it
    buffer: deque = deque()

    n = len(diffs)
    selected = None
    if sample_times is not None:
        times = ev.loc[ev["kind_"].eq(1), "ts_local"].to_numpy()
        indices = np.unique(np.searchsorted(times, sample_times, side="right") - 1)
        indices = indices[indices >= 0]
        selected = np.zeros(n, dtype=bool)
        selected[indices] = True
        n = len(indices)
    out_ts = np.empty(n, np.int64)
    out_tx = np.full(n, np.nan)
    out_u = np.full(n, -1, np.int64)
    out_valid = np.zeros(n, bool)
    out = np.full((n, 4 * levels), np.nan)      # bid px | bid qty | ask px | ask qty
    band = np.full((n, 2), np.nan) if band_bps is not None else None
    row = 0

    def apply(d) -> None:
        for p, q in zip(d.bid_px, d.bid_qty):
            bids.set(p, q)
        for p, q in zip(d.ask_px, d.ask_qty):
            asks.set(p, q)

    def continues(d) -> bool:
        if futures:
            return d.prev_final_update_id == last_u
        return d.first_update_id == last_u + 1

    def first_after(d, L) -> str:
        """First diff after a snapshot with last id L: 'old', 'bridge' or 'gap'."""
        if d.final_update_id < L or (not futures and d.final_update_id == L):
            return "old"
        lo = L if futures else L + 1
        return "bridge" if d.first_update_id <= lo <= d.final_update_id else "gap"

    def bridge(L) -> bool:
        """Start from a snapshot with last id L and replay the buffer. False on a gap."""
        nonlocal last_u, fresh
        last_u, fresh = L, True
        for d in buffer:
            if not step(d):
                return False
        return True

    def step(d) -> bool:
        """Apply one diff to a synced book. False means a sequence break."""
        nonlocal last_u, fresh
        if fresh:                                  # first diff after the snapshot
            kind = first_after(d, last_u)
            if kind == "old":
                st.skipped_old += 1
                return True
            if kind == "gap":
                return False
            fresh = False
        elif d.final_update_id <= last_u:          # copy or old message
            st.skipped_old += 1
            return True
        elif not continues(d):
            return False
        apply(d)
        last_u = d.final_update_id
        st.applied += 1
        return True

    for e in ev.itertuples(index=False):
        if e.kind_ == 0:                                       # ---- snapshot
            st.snapshots += 1
            if valid:
                st.snapshots_unused += 1                       # already in sync
                continue
            bids.load(e.bid_px, e.bid_qty)
            asks.load(e.ask_px, e.ask_qty)
            if bridge(e.last_update_id):
                valid = True
                st.resyncs += 1
                buffer.clear()
            else:
                st.snapshots_unused += 1
            continue

        st.diffs += 1                                          # ---- diff
        if not valid:
            buffer.append(e)
            if len(buffer) > MAX_BUFFER:
                buffer.popleft()
                st.buffer_overflows += 1
        elif not step(e):                                      # sequence break
            valid = False
            st.breaks += 1
            st.break_times.append(int(e.ts_local))
            buffer.clear()
            buffer.append(e)

        crossed = valid and bool(bids.keys and asks.keys and -bids.keys[0] >= asks.keys[0])
        st.crossed_rows += crossed
        if selected is not None and not selected[st.diffs - 1]:
            continue

        out_ts[row] = e.ts_local
        out_tx[row] = e.ts_exchange if e.ts_exchange is not None else np.nan
        out_valid[row] = valid
        if valid:
            out_u[row] = last_u
            bp, bq = bids.top(levels)
            ap, aq = asks.top(levels)
            out[row, 0:len(bp)] = bp
            out[row, levels:levels + len(bq)] = bq
            out[row, 2 * levels:2 * levels + len(ap)] = ap
            out[row, 3 * levels:3 * levels + len(aq)] = aq
            if band is not None and bp and ap and not crossed:
                band[row] = bids.band_quantity(band_bps), asks.band_quantity(band_bps)
        row += 1

    names = ([f"bid_px_{i}" for i in range(1, levels + 1)] + [f"bid_qty_{i}" for i in range(1, levels + 1)]
             + [f"ask_px_{i}" for i in range(1, levels + 1)] + [f"ask_qty_{i}" for i in range(1, levels + 1)])
    book = pd.DataFrame(out[:row], columns=names)
    book.insert(0, "ts_local", out_ts[:row])
    book.insert(1, "ts_exchange", out_tx[:row])
    book.insert(2, "update_id", out_u[:row])
    book.insert(3, "book_valid", out_valid[:row])
    if band is not None:
        book[["bid_band_qty", "ask_band_qty"]] = band[:row]
    return book, st


def validity_summary(book: pd.DataFrame) -> dict:
    """How much time the book was not usable, and in how many pieces.

    The state of each row holds until the next row (piecewise constant in ts_local).
    """
    if book.empty:
        return {}
    t = book["ts_local"].to_numpy()
    v = book["book_valid"].to_numpy()
    dur = np.diff(t, append=t[-1]) / 1e6
    total = (t[-1] - t[0]) / 1e6
    invalid = float(dur[~v].sum())
    # contiguous invalid stretches
    starts = np.flatnonzero(~v & np.r_[True, v[:-1]])
    ends = np.flatnonzero(~v & np.r_[v[1:], True])
    lengths = [(t[min(e + 1, len(t) - 1)] - t[s]) / 1e6 for s, e in zip(starts, ends)]
    return {"hours": round(total / 3600, 2),
            "invalid_seconds": round(invalid, 1),
            "invalid_pct": round(100 * invalid / total, 3) if total else None,
            "invalid_stretches": len(lengths),
            "longest_invalid_s": round(max(lengths), 1) if lengths else 0.0,
            "invalid_stretches_s": [round(x, 1) for x in lengths]}


def check_against_bookticker(book: pd.DataFrame, bt: pd.DataFrame, tol: float = 1e-9) -> dict:
    """Compare the rebuilt best bid/ask with bookTicker at the same arrival time.

    bookTicker and depth come from different streams, so small timing differences are
    normal; a large disagreement rate means the reconstruction is wrong.
    """
    b = book.loc[book["book_valid"], ["ts_local", "bid_px_1", "ask_px_1"]]
    m = pd.merge_asof(b.sort_values("ts_local"),
                      bt[["ts_local", "bid_px", "ask_px"]].sort_values("ts_local"),
                      on="ts_local", direction="backward")
    m = m.dropna()
    same = (abs(m["bid_px_1"] - m["bid_px"]) <= tol) & (abs(m["ask_px_1"] - m["ask_px"]) <= tol)
    # within one tick of each other on both sides
    near = (abs(m["bid_px_1"] - m["bid_px"]) <= 0.11) & (abs(m["ask_px_1"] - m["ask_px"]) <= 0.11)
    return {"rows": len(m), "best_equal_pct": round(100 * same.mean(), 2),
            "best_within_0.1_pct": round(100 * near.mean(), 2)}
