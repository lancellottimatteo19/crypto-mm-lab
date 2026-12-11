"""Tests for src/raven/deepbook.py on hand-made diffs and snapshots."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from raven.deepbook import LevelHistory  # noqa: E402

S = 1_000_000


def snaps(rows):
    return pd.DataFrame([{"ts_local": t, "last_update_id": L, "bid_px": [p for p, _ in b],
                          "bid_qty": [q for _, q in b], "ask_px": [p for p, _ in a],
                          "ask_qty": [q for _, q in a]} for t, L, b, a in rows])


def diffs(rows):
    return pd.DataFrame([{"ts_local": t, "final_update_id": u, "bid_px": [p for p, _ in b],
                          "bid_qty": [q for _, q in b], "ask_px": [p for p, _ in a],
                          "ask_qty": [q for _, q in a]} for t, u, b, a in rows])


BIDS = [(100.0, 1.0), (99.0, 2.0), (95.0, 3.0)]
ASKS = [(101.0, 1.0), (105.0, 4.0)]


def test_snapshot_values_zero_inside_range_unknown_outside():
    lv = LevelHistory(diffs([(5 * S, 20, [(90.0, 7.0)], [])]), snaps([(1 * S, 10, BIDS, ASKS)]))
    assert lv.qty_at("buy", 99.0, 2 * S) == 2.0
    assert lv.qty_at("buy", 97.0, 2 * S) == 0.0          # inside the snapshot range, absent
    assert np.isnan(lv.qty_at("buy", 90.0, 2 * S))       # below the range, never updated
    assert lv.qty_at("buy", 90.0, 6 * S) == 7.0          # known once a diff touches it
    assert np.isnan(lv.qty_at("buy", 99.0, 0))           # nothing received yet


def test_diffs_override_and_stale_snapshot_is_ignored():
    d = diffs([(2 * S, 11, [(99.0, 5.0)], []),
               (3 * S, 30, [(99.0, 6.0)], [])])          # newer than the late snapshot below
    s = snaps([(1 * S, 10, BIDS, ASKS), (4 * S, 25, BIDS, ASKS)])  # L=25 arrives after u=30
    lv = LevelHistory(d, s)
    assert lv.qty_at("buy", 99.0, 2 * S) == 5.0
    assert lv.qty_at("buy", 99.0, 5 * S) == 6.0          # not reset to the stale 2.0
