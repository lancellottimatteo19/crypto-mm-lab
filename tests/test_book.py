"""Tests for src/raven/book.py on small hand-made sequences (no data files needed).

Run from the repository root:   python -m pytest -q tests
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from raven.book import build_book, validity_summary  # noqa: E402

S = 1_000_000  # one second in microseconds


def snap(ts, L, bids, asks):
    return {"ts_local": ts, "ts_request": ts - 1000, "last_update_id": L,
            "bid_px": [p for p, _ in bids], "bid_qty": [q for _, q in bids],
            "ask_px": [p for p, _ in asks], "ask_qty": [q for _, q in asks]}


def diff(ts, U, u, pu=None, bids=(), asks=()):
    return {"ts_local": ts, "ts_exchange": ts - 100_000, "first_update_id": U,
            "final_update_id": u, "prev_final_update_id": pu,
            "bid_px": [p for p, _ in bids], "bid_qty": [q for _, q in bids],
            "ask_px": [p for p, _ in asks], "ask_qty": [q for _, q in asks]}


BOOK = dict(bids=[(100.0, 1.0), (99.0, 2.0)], asks=[(101.0, 1.0), (102.0, 3.0)])


def test_spot_bridge_apply_and_skip_old():
    snaps = pd.DataFrame([snap(2 * S, 10, **BOOK)])
    diffs = pd.DataFrame([
        diff(1 * S, 5, 9),                                  # older than the snapshot
        diff(int(1.5 * S), 10, 12, bids=[(100.5, 4.0)]),    # bridges: U <= 11 <= u, buffered
        diff(3 * S, 13, 13, asks=[(101.0, 0.0)]),           # removes best ask
        diff(4 * S, 13, 13),                                # copy: skipped, no break
        diff(5 * S, 14, 15, bids=[(99.0, 0.0)]),
    ])
    book, st = build_book(None, "binance_spot", diffs=diffs, snaps=snaps, levels=3)
    assert st.breaks == 0 and st.resyncs == 1 and st.crossed_rows == 0
    assert book["book_valid"].tolist() == [False, False, True, True, True]
    last = book.iloc[-1]
    assert last["bid_px_1"] == 100.5 and last["bid_qty_1"] == 4.0
    assert last["bid_px_2"] == 100.0 and np.isnan(last["bid_px_3"])   # 99 was removed
    assert last["ask_px_1"] == 102.0
    assert last["update_id"] == 15


def test_spot_break_until_next_snapshot():
    snaps = pd.DataFrame([snap(1 * S, 10, **BOOK), snap(10 * S, 30, **BOOK)])
    diffs = pd.DataFrame([
        diff(2 * S, 11, 12),
        diff(3 * S, 20, 21),       # gap: 13..19 missing -> invalid
        diff(4 * S, 22, 22),
        diff(11 * S, 31, 31),      # after the second snapshot -> valid again
    ])
    book, st = build_book(None, "binance_spot", diffs=diffs, snaps=snaps)
    assert book["book_valid"].tolist() == [True, False, False, True]
    assert st.breaks == 1 and st.resyncs == 2
    assert np.isnan(book.loc[1, "bid_px_1"])            # nothing output while invalid
    assert book.loc[1:2, ["bid_px_1", "bid_qty_1", "ask_px_1", "ask_qty_1"]].isna().all().all()
    summ = validity_summary(book)
    assert summ["invalid_stretches"] == 1 and summ["invalid_seconds"] == 8.0


def test_futures_uses_pu_and_L_rule():
    snaps = pd.DataFrame([snap(1 * S, 100, **BOOK)])
    diffs = pd.DataFrame([
        diff(2 * S, 95, 100, pu=94),                         # u == L: futures applies it
        diff(3 * S, 101, 105, pu=100, asks=[(100.8, 1.0)]),
        diff(4 * S, 106, 110, pu=104),                       # pu != 105 -> break
    ])
    book, st = build_book(None, "binance_um", diffs=diffs, snaps=snaps)
    assert book["book_valid"].tolist() == [True, True, False]
    assert book.loc[1, "ask_px_1"] == 100.8
    assert st.breaks == 1


def test_price_band_is_inclusive_causal_and_requires_snapshot_coverage():
    snaps = pd.DataFrame([snap(S, 10,
        bids=[(100.0, 100.0), (99.99, 2.0), (99.98, 3.0)],
        asks=[(101.0, 100.0), (101.01, 4.0), (101.02, 5.0)])])
    diffs = pd.DataFrame([
        diff(2 * S, 11, 11),
        diff(2 * S + 1, 12, 12, bids=[(99.995, 7.0)]),
        diff(4 * S, 13, 13, bids=[(100.0, 0.0), (99.995, 0.0), (99.99, 0.0)]),
        diff(5 * S, 15, 15),
    ])
    full, full_stats = build_book(None, "binance_spot", diffs=diffs, snaps=snaps)
    sampled, sampled_stats = build_book(None, "binance_spot", diffs=diffs, snaps=snaps,
                                        sample_times=np.array([2, 3, 4, 5]) * S, band_bps=1)
    pd.testing.assert_frame_equal(sampled[full.columns], full)
    assert full_stats == sampled_stats
    np.testing.assert_allclose(sampled["bid_band_qty"], [2.0, 9.0, np.nan, np.nan])
    np.testing.assert_allclose(sampled["ask_band_qty"], [4.0, 4.0, 4.0, np.nan])
