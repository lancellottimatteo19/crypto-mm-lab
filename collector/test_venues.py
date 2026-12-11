"""Tests for venues.py: one sample message per venue and stream, parsed and written.
No network.  Run from this folder:   python -m pytest -q test_venues.py
"""
import asyncio
import json
import sys
from pathlib import Path

import pyarrow.dataset as ds

sys.path.insert(0, str(Path(__file__).parent))
import venues as v  # noqa: E402

# ---------------------------------------------------------------- sample messages (shapes from the docs)
BYBIT_BOOK1 = {"topic": "orderbook.1.BTCUSDT", "type": "snapshot", "ts": 1796140000000,
               "data": {"s": "BTCUSDT", "b": [["90000.1", "0.5"]], "a": [["90000.2", "1.2"]], "u": 77, "seq": 9}}
BYBIT_BOOK50 = {"topic": "orderbook.50.BTCUSDT", "type": "delta", "ts": 1796140000001,
                "data": {"s": "BTCUSDT", "b": [["90000.0", "0"]], "a": [["90001.0", "2"]], "u": 78, "seq": 10}}
BYBIT_TRADE = {"topic": "publicTrade.BTCUSDT", "type": "snapshot", "ts": 1796140000002,
               "data": [{"T": 1796140000002, "s": "BTCUSDT", "S": "Buy", "v": "0.01", "p": "90000.2", "i": "t1"}]}
BYBIT_LIQ = {"topic": "allLiquidation.BTCUSDT", "type": "snapshot", "ts": 1796140000003,
             "data": [{"T": 1796140000003, "s": "BTCUSDT", "S": "Sell", "v": "0.2", "p": "89990"}]}
OKX_BOOKS = {"arg": {"channel": "books", "instId": "BTC-USDT"}, "action": "update",
             "data": [{"asks": [["90001", "1", "0", "2"]], "bids": [["90000", "0.5", "0", "1"]],
                       "ts": "1796140000004", "checksum": -123, "prevSeqId": 5, "seqId": 6}]}
OKX_BOOKS5 = {"arg": {"channel": "books5", "instId": "BTC-USDT"},
              "data": [{"asks": [["90001", "1", "0", "2"]] * 5, "bids": [["90000", "0.5", "0", "1"]] * 5,
                        "instId": "BTC-USDT", "ts": "1796140000005", "seqId": 7}]}
OKX_BBO = {"arg": {"channel": "bbo-tbt", "instId": "BTC-USDT"},
           "data": [{"asks": [["90001", "1", "0", "2"]], "bids": [["90000", "0.5", "0", "1"]],
                     "ts": "1796140000006", "seqId": 8}]}
OKX_TRADE = {"arg": {"channel": "trades", "instId": "BTC-USDT"},
             "data": [{"instId": "BTC-USDT", "tradeId": "9", "px": "90000", "sz": "0.1", "side": "sell",
                       "ts": "1796140000007"}]}
OKX_LIQ = {"arg": {"channel": "liquidation-orders", "instType": "SWAP"},
           "data": [{"instId": "BTC-USDT-SWAP", "details": [{"side": "buy", "sz": "3", "bkPx": "89000",
                                                             "ts": "1796140000008"}]},
                    {"instId": "ETH-USDT-SWAP", "details": [{"side": "buy", "sz": "1", "bkPx": "3000",
                                                             "ts": "1796140000008"}]}]}
BITGET_BOOK1 = {"action": "snapshot", "arg": {"instType": "SPOT", "channel": "books1", "instId": "BTCUSDT"},
                "data": [{"asks": [["90001", "1"]], "bids": [["90000", "2"]], "seq": 11, "ts": "1796140000009"}]}
BITGET_TRADE = {"action": "update", "arg": {"instType": "SPOT", "channel": "trade", "instId": "BTCUSDT"},
                "data": [{"ts": "1796140000010", "price": "90000", "size": "0.3", "side": "buy", "tradeId": "12"}]}
COINBASE_TICKER = {"type": "ticker", "sequence": 13, "product_id": "BTC-USD", "price": "90000",
                   "best_bid": "89999.99", "best_bid_size": "0.1", "best_ask": "90000.00",
                   "best_ask_size": "0.2", "time": "2026-12-01T16:00:00.123456Z"}
COINBASE_MATCH = {"type": "match", "trade_id": 14, "sequence": 15, "side": "sell", "size": "0.01",
                  "price": "90000", "time": "2026-12-01T16:00:00.5Z"}
KRAKEN_TICKER = {"channel": "ticker", "type": "update",
                 "data": [{"symbol": "BTC/USD", "bid": 90000.0, "bid_qty": 1.0, "ask": 90000.1, "ask_qty": 2.0}]}
KRAKEN_TRADE = {"channel": "trade", "type": "update",
                "data": [{"symbol": "BTC/USD", "side": "buy", "price": 90000.1, "qty": 0.05,
                          "trade_id": 16, "timestamp": "2026-12-01T16:00:01.000000Z"}]}
HL_BBO = {"channel": "bbo", "data": {"coin": "BTC", "time": 1796140000011,
                                      "bbo": [{"px": "90000", "sz": "1", "n": 3}, {"px": "90001", "sz": "2", "n": 1}]}}
HL_TRADES = {"channel": "trades", "data": [{"coin": "BTC", "side": "A", "px": "90000", "sz": "0.4",
                                            "time": 1796140000012, "hash": "0x", "tid": 17}]}


def test_every_parser_reads_its_sample():
    cases = [(v.parse_bybit, BYBIT_BOOK1, "bbo"), (v.parse_bybit, BYBIT_BOOK50, "book"),
             (v.parse_bybit, BYBIT_TRADE, "trade"), (v.parse_bybit, BYBIT_LIQ, "liquidation"),
             (v.parse_okx, OKX_BOOKS, "book"), (v.parse_okx, OKX_BOOKS5, "book5"),
             (v.parse_okx, OKX_BBO, "bbo"), (v.parse_okx, OKX_TRADE, "trade"),
             (v.parse_okx, OKX_LIQ, "liquidation"), (v.parse_bitget, BITGET_BOOK1, "bbo"),
             (v.parse_bitget, BITGET_TRADE, "trade"), (v.parse_coinbase, COINBASE_TICKER, "bbo"),
             (v.parse_coinbase, COINBASE_MATCH, "trade"), (v.parse_kraken, KRAKEN_TICKER, "bbo"),
             (v.parse_kraken, KRAKEN_TRADE, "trade"), (v.parse_hyperliquid, HL_BBO, "bbo"),
             (v.parse_hyperliquid, HL_TRADES, "trade")]
    for parse, msg, stream in cases:
        out = parse(msg)
        assert out and all(s == stream for s, _, _ in out), (parse.__name__, stream)
        for _, fields, _ in out:     # every field belongs to the stream's schema
            assert set(fields) <= set(v.VENUE_SCHEMAS[stream].names)


BYBIT_TICKER_DELTA = {"topic": "tickers.BTCUSDT", "type": "delta", "ts": 1796140000013,
                      "data": {"symbol": "BTCUSDT", "markPrice": "90010.5"}}   # only changed fields
OKX_FUNDING = {"arg": {"channel": "funding-rate", "instId": "BTC-USDT-SWAP"},
               "data": [{"fundingRate": "0.0001", "fundingTime": "1796155200000",
                         "instId": "BTC-USDT-SWAP", "ts": "1796140000014"}]}


def test_funding_messages():
    (s, f, _), = v.parse_bybit(BYBIT_TICKER_DELTA)
    assert s == "funding" and f["mark_px"] == 90010.5 and f["funding_rate"] is None
    (s, f, _), = v.parse_okx(OKX_FUNDING)
    assert s == "funding" and f["funding_rate"] == 0.0001 and f["next_funding_time"] == 1796155200000000
    assert set(f) <= set(v.VENUE_SCHEMAS["funding"].names)


def test_okx_liquidations_keep_only_btc():
    out = v.parse_okx(OKX_LIQ)
    assert len(out) == 1 and out[0][1]["instrument"] == "BTC-USDT-SWAP"


def test_coinbase_taker_side_is_opposite_of_maker_side():
    assert v.parse_coinbase(COINBASE_MATCH)[0][1]["taker_side"] == "buy"


def test_iso_times_keep_microseconds():
    assert v._iso_us("2026-12-01T16:00:00.123456789Z") % 1_000_000 == 123456
    assert v._iso_us("2026-12-01T16:00:00.5Z") % 1_000_000 == 500000


def test_rows_are_written_with_schema_and_duplicates_dropped(tmp_path):
    cfg = {"data_dir": str(tmp_path / "data"), "log_dir": str(tmp_path / "logs"), "feeds": [
        {"name": "okx_spot", "venue": "okx_spot", "url": "wss://x", "parser": "okx",
         "subscribe": [], "streams": ["book", "book5", "bbo", "trade"]}]}
    app = v.VenuesCollector(cfg)
    feed = app.feeds[0]
    for msg in (OKX_BOOKS, OKX_BOOKS5, OKX_BBO, OKX_TRADE, OKX_TRADE):   # trade twice
        feed._handle(json.dumps(msg), v.now_us(), "c1")
    feed._handle("pong", v.now_us(), "c1")                                 # not JSON: ignored
    asyncio.run(app.sink.flush())
    for stream, n in [("book", 1), ("book5", 1), ("bbo", 1), ("trade", 1)]:
        t = ds.dataset(app.data_dir / "venue=okx_spot" / f"stream={stream}",
                       format="parquet", partitioning="hive").to_table()
        assert t.num_rows == n, stream
    assert app.stats.dupes[("okx_spot", "trade")] == 1


def test_kraken_rows_without_id_are_all_kept(tmp_path):
    cfg = {"data_dir": str(tmp_path / "data"), "log_dir": str(tmp_path / "logs"), "feeds": [
        {"name": "kraken", "venue": "kraken", "url": "wss://x", "parser": "kraken",
         "subscribe": [], "streams": ["bbo", "trade"]}]}
    app = v.VenuesCollector(cfg)
    app.feeds[0]._handle(json.dumps(KRAKEN_TICKER), v.now_us(), "c1")
    app.feeds[0]._handle(json.dumps(KRAKEN_TICKER), v.now_us() + 1, "c1")
    assert app.stats.total[("kraken", "bbo")] == 2


def test_config_file_matches_parsers_and_schemas():
    import yaml
    cfg = yaml.safe_load((Path(__file__).parent / "venues.yaml").read_text())
    for f in cfg["feeds"]:
        assert f["parser"] in v.PARSERS
        assert set(f["streams"]) <= set(v.VENUE_SCHEMAS)
