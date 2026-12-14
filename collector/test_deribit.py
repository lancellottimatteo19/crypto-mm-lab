"""Tests for deribit_options.py. No network.  Run from this folder:
    python -m pytest -q test_deribit.py
Sample messages follow the shapes in Deribit's API documentation.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import deribit_options as d  # noqa: E402

CALL = "BTC-27MAR26-100000-C"
SNAPSHOT = {"type": "snapshot", "instrument_name": CALL, "timestamp": 1796140000000, "state": "open",
            "best_bid_price": 0.05, "best_bid_amount": 10, "best_ask_price": 0.052, "best_ask_amount": 5,
            "mark_price": 0.051, "last_price": 0.05, "bid_iv": 49.5, "ask_iv": 51.0, "mark_iv": 50.2,
            "underlying_price": 91000.0, "underlying_index": "BTC-27MAR26", "index_price": 90000.0,
            "interest_rate": 0.0, "open_interest": 120.5, "estimated_delivery_price": 90000.0,
            "greeks": {"delta": 0.45, "gamma": 0.00002, "vega": 150.0, "theta": -60.0, "rho": 30.0},
            "stats": {"volume": 1.0}}
CHANGE = {"type": "change", "instrument_name": CALL, "timestamp": 1796140001000,
          "best_bid_price": 0.051, "mark_iv": 50.4, "greeks": {"delta": 0.46}}


def test_ticker_changes_are_merged_into_full_rows():
    book = d.TickerBook()
    row1, key1 = book.apply(SNAPSHOT)
    row2, key2 = book.apply(CHANGE)
    assert row1["update"] == "snapshot" and row2["update"] == "change"
    assert key1 != key2
    # changed fields are new, unchanged fields are carried over
    assert row2["bid_px"] == 0.051 and row2["mark_iv"] == 50.4 and row2["delta"] == 0.46
    assert row2["ask_px"] == 0.052 and row2["gamma"] == 0.00002 and row2["underlying_px"] == 91000.0
    assert row2["ts_exchange"] == 1796140001000 * 1000 and row2["symbol"] == CALL
    # the first row is not changed afterwards
    assert row1["bid_px"] == 0.05 and row1["delta"] == 0.45
    # every column belongs to the table
    assert set(row2) <= set(d.SCHEMAS["opt_ticker"].names)


def test_new_snapshot_replaces_old_state():
    book = d.TickerBook()
    book.apply(SNAPSHOT)
    fresh = {"type": "snapshot", "instrument_name": CALL, "timestamp": 1796140002000, "mark_iv": 55.0}
    row, _ = book.apply(fresh)
    assert row["mark_iv"] == 55.0 and "bid_px" not in row      # nothing left from before


def test_missing_type_first_is_snapshot_then_change():
    book = d.TickerBook()
    a = {k: v for k, v in SNAPSHOT.items() if k != "type"}
    b = {k: v for k, v in CHANGE.items() if k != "type"}
    assert book.apply(a)[0]["update"] == "snapshot"
    assert book.apply(b)[0]["update"] == "change"
    book.forget(CALL)                                   # after a resubscribe
    assert book.apply(a)[0]["update"] == "snapshot"


def test_trades_marks_index_dvol_instruments():
    trades = [{"trade_seq": 7, "trade_id": "123456", "timestamp": 1796140000500, "tick_direction": 1,
               "price": 0.051, "mark_price": 0.0505, "iv": 50.1, "instrument_name": CALL,
               "index_price": 90000.0, "direction": "buy", "amount": 1.5}]
    (stream, row, key), = d.parse_trades(trades)
    assert stream == "opt_trade" and key == "123456" and row["qty"] == 1.5 and row["taker_side"] == "buy"
    assert row["block_trade"] is False and set(row) <= set(d.SCHEMAS["opt_trade"].names)

    marks = d.parse_marks([{"timestamp": 1796140000600, "mark_price": 0.0505, "iv": 0.502,
                            "instrument_name": CALL}])
    assert marks[CALL] == (1796140000600000, 0.0505, 0.502)

    s, row, _ = d.parse_index({"index_name": "btc_usd", "price": 90000.5, "timestamp": 1796140000700})
    assert s == "index" and row["price"] == 90000.5
    s, row, _ = d.parse_dvol({"index_name": "btc_usd", "volatility": 48.3, "timestamp": 1796140000800})
    assert s == "dvol" and row["dvol"] == 48.3

    row = d.parse_instrument({"instrument_name": CALL, "kind": "option", "option_type": "call",
                              "strike": 100000.0, "expiration_timestamp": 1806134400000,
                              "creation_timestamp": 1790000000000, "tick_size": 0.0001,
                              "contract_size": 1.0, "min_trade_amount": 0.1, "is_active": True})
    assert row["strike"] == 100000.0 and set(row) <= set(d.SCHEMAS["instruments"].names)


def test_forward_delta_known_values():
    # at the money, short expiry: call delta just above 0.5, put = call - 1
    c = d.forward_delta(100.0, 100.0, 0.1, 0.5, True)
    p = d.forward_delta(100.0, 100.0, 0.1, 0.5, False)
    assert 0.5 < c < 0.55 and abs(c - p - 1) < 1e-12
    # deep in / out of the money
    assert d.forward_delta(100.0, 50.0, 0.1, 0.5, True) > 0.99
    assert d.forward_delta(100.0, 200.0, 0.1, 0.5, True) < 0.01


def test_select_strikes_by_expiry_and_delta():
    now = 1_800_000_000_000_000                       # microseconds
    day = 24 * 3600 * 1_000_000
    soon, far = now + 30 * day, now + 200 * day
    inst = {}
    marks = {}
    for k in (50_000, 90_000, 100_000, 110_000, 200_000):
        for cp in ("call", "put"):
            for exp, tag in ((soon, "S"), (far, "F")):
                name = f"BTC-{tag}-{k}-{cp[0].upper()}"
                inst[name] = {"strike": float(k), "expiry_ts": exp, "option_type": cp}
                marks[name] = (now, 0.01, 0.5)
    got = d.select_strikes(inst, marks, {soon: 100_000.0}, 100_000.0, now,
                           max_days=92, delta_min=0.05, delta_max=0.95)
    # only the near expiry; far strikes (50k, 200k) are outside the delta band
    assert got == {f"BTC-S-{k}-{c}" for k in (90_000, 100_000, 110_000) for c in "CP"}
    # an option without a mark is skipped; vol given in % works the same
    marks_pct = {n: (now, 0.01, 50.0) for n in marks if n != "BTC-S-90000-C"}
    got2 = d.select_strikes(inst, marks_pct, {}, 100_000.0, now, 92, 0.05, 0.95)
    assert got2 == got - {"BTC-S-90000-C"}
