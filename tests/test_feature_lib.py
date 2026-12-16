"""Tests for src/raven/feature_lib.py and the holdout guard."""
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from raven import feature_lib as fl  # noqa: E402
from raven.io import to_us  # noqa: E402
from raven.periods import check_outside_holdout  # noqa: E402

SAMPLE = Path(__file__).resolve().parents[1] / "sample_data"
START, END = "2026-12-01 14:46:00", "2026-12-01 14:50:00"
BLOCK_COLUMNS = ["s_bid_age_log", "s_ask_age_log", "s_micro_bps", "s_signed_vol_15s",
                 "s_slope_imb", "s_slope_log", "s_ofi_100ms", "s_ofi_1s", "s_ofi_60s"]


def test_l1_ofi_cases():
    # bid up (+new qty), bid same (+change), ask down (-new qty)
    ofi = fl.l1_ofi(np.array([10., 11, 11, 11]), np.array([1., 2, 3, 3]),
                    np.array([12., 12, 12, 11.5]), np.array([1., 1, 1, 4]))
    assert ofi.tolist() == [0, 2, 1, -4]


def test_last_change_time():
    ts = np.array([1, 2, 3, 4, 5])
    assert fl.last_change_time(ts, np.array([5., 5, 6, 6, 5])).tolist() == [1, 1, 3, 3, 5]


def test_microprice_is_half_spread_times_imbalance():
    t = fl.build_table(SAMPLE, START, END, ["s_micro_bps"], cache_dir=None, log=lambda m: None)
    ok = t["s_micro_bps"].notna()
    assert ok.mean() > 0.9
    assert np.all(np.abs(t.loc[ok, "s_micro_bps"]) < 50)


def _truncated_copy(tmp_path, cut_us):
    """Copy of the sample keeping only rows that had arrived by cut_us."""
    for f in SAMPLE.glob("venue=*/stream=*/date=*/hour=*/*.parquet"):
        table = pq.read_table(f)
        table = table.filter(np.asarray(table["ts_local"]) <= cut_us)
        out = tmp_path / f.relative_to(SAMPLE)
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, out)
    return tmp_path


def test_features_only_use_the_past(tmp_path):
    """Deleting every row after T must not change any feature at t <= T."""
    cut = to_us("2026-12-01 14:48:30")
    cols = BLOCK_COLUMNS + ["s_ret_60s"]
    full = fl.build_table(SAMPLE, START, END, cols, cache_dir=None, log=lambda m: None)
    part = fl.build_table(_truncated_copy(tmp_path, cut), START, END, cols,
                          cache_dir=None, log=lambda m: None)
    past = full["t"] <= cut
    for c in cols + ["s_qi", "p_qi"]:
        a, b = full.loc[past, c].to_numpy(), part.loc[past, c].to_numpy()
        assert np.array_equal(a, b, equal_nan=True), c
    assert full.loc[past, BLOCK_COLUMNS].notna().any().all()     # the test is not vacuous


def test_cache_gives_the_same_table(tmp_path, monkeypatch):
    monkeypatch.setattr(fl.time, "time", lambda: 4e9)          # every hour counts as complete
    a = fl.build_table(SAMPLE, START, END, BLOCK_COLUMNS, cache_dir=tmp_path, log=lambda m: None)
    assert list(tmp_path.glob("*/*.parquet"))
    b = fl.build_table(SAMPLE, START, END, BLOCK_COLUMNS, cache_dir=tmp_path, log=lambda m: None)
    assert a.equals(b)


def test_holdout_guard():
    check_outside_holdout(to_us("2026-11-30 14:00"), to_us("2026-12-04 10:00"))
    check_outside_holdout(to_us("2026-12-06 00:00"), to_us("2026-12-15 00:00"))
    with pytest.raises(ValueError):
        check_outside_holdout(to_us("2026-12-03 00:00"), to_us("2026-12-04 11:30"))
    with pytest.raises(ValueError):       # its 3 h of feature history would reach the holdout
        check_outside_holdout(to_us("2026-12-05 13:00"), to_us("2026-12-06 00:00"))


def test_decayed_sum_matches_the_recursion():
    s = 1_000_000
    ts = np.array([0, 1, 3]) * s
    f = np.array([1.0, 2.0, -1.0])
    out = fl.decayed_sum(ts, f, np.array([0, 2, 3, 5]) * s, half_life_s=1)
    # e(0)=1; e(1)=0.5+2=2.5; at t=2: 1.25; e(3)=2.5*0.25-1=-0.375; at t=5: -0.375/4
    assert np.allclose(out, [1.0, 1.25, -0.375, -0.09375])


def test_decayed_features_are_causal(tmp_path):
    cut = to_us("2026-12-01 14:48:30")
    cols = ["s_ofi_decay_1s", "s_ofi_decay_30s", "s_flow_decay_5s"]
    full = fl.build_table(SAMPLE, START, END, cols, cache_dir=None, log=lambda m: None)
    part = fl.build_table(_truncated_copy(tmp_path, cut), START, END, cols, cache_dir=None, log=lambda m: None)
    past = full["t"] <= cut
    for c in cols:
        assert np.array_equal(full.loc[past, c].to_numpy(), part.loc[past, c].to_numpy(), equal_nan=True), c
    assert (full.loc[past, cols].abs() > 0).any().all()


def test_used_fresh_days_are_refused():
    from raven.periods import check_fresh_unused
    check_fresh_unused(to_us("2026-12-15 00:00"))
    with pytest.raises(ValueError):
        check_fresh_unused(to_us("2026-12-10 00:00"))


def _decay_loop(ts, f, lam):
    e, acc, prev = [], 0.0, ts[0]
    for t, x in zip(ts, f):
        acc = acc * np.exp(-lam * (t - prev)) + x
        e.append(acc)
        prev = t
    return np.array(e)


def test_vectorised_decay_matches_the_loop():
    rng = np.random.default_rng(5)
    for half_life in (0.1, 1, 30):
        ts = np.cumsum(rng.integers(1, 200_000, 50_000))            # irregular arrivals, us
        f = rng.normal(size=len(ts)) * rng.lognormal(size=len(ts))
        lam = np.log(2) / (half_life * 1e6)
        assert np.allclose(fl._decayed_at_events(ts, f, lam), _decay_loop(ts, f, lam),
                           rtol=1e-9, atol=1e-9)


def test_shared_quote_read_equals_a_direct_read():
    """The per-hour shared read must return exactly what a direct read of the window returns."""
    from raven import io as rio
    h = to_us("2026-12-01 14:00")
    fl._HOUR["start"] = h
    try:
        for venue in ("binance_spot", "binance_um"):
            for a, b in (("2026-12-01 14:44:00", "2026-12-01 14:49:00"), ("2026-12-01 14:47:10", "2026-12-01 15:00:30")):
                got = fl._quotes(SAMPLE, venue, to_us(a), to_us(b))
                want = rio.load(SAMPLE, venue, "bookTicker", to_us(a), to_us(b),
                                columns=["bid_px", "bid_qty", "ask_px", "ask_qty"]).to_pandas()
                assert got[["ts_local", "bid_px", "bid_qty", "ask_px", "ask_qty"]].reset_index(drop=True).equals(
                    want[["ts_local", "bid_px", "bid_qty", "ask_px", "ask_qty"]].reset_index(drop=True))
    finally:
        fl._HOUR["start"] = None
        fl._QUOTE_MEMO.clear()
