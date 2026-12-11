"""Collector for other BTC venues (Bybit, OKX, Bitget, Coinbase, Kraken, Hyperliquid).

Runs as its own service (raven-venues), next to the Binance collector, so a problem
here never touches the Binance data. It reuses the Binance collector's building blocks
(Parquet writing, duplicate filter, health counters, CSV logs) from collector.py.

WHAT IS STORED (one table per stream, same folder layout as Binance):
    bbo          best bid / ask (with quantities) at every update
    trade        every trade: price, quantity, taker side, trade id
    book         deep order book, RAW: the snapshot and every change exactly as
                 sent, with the sequence numbers and checksum. The book is rebuilt
                 later, in the research code, where gaps can be detected (the same
                 choice as for Binance depth).
    book5        the 5 best levels on each side, as a ready-made picture (OKX)
    liquidation  forced liquidations (Bybit and OKX perpetuals)
    funding      funding rate (+ mark and index price on Bybit) of the perpetuals

On the Bybit and OKX perpetuals (venues bybit_linear, okx_swap) we keep best bid/ask,
trades, funding and liquidations, but no deep book. OKX perpetual quantities are in
contracts (1 contract of BTC-USDT-SWAP = 0.01 BTC).

Every row has `ts_local` (arrival time on our server, microseconds UTC) and, when the
venue sends one, `ts_exchange`.

USAGE
    python venues.py --config venues.yaml
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import shutil
import time
import uuid
from datetime import datetime, timezone

import pyarrow as pa
import yaml
from websockets.asyncio.client import connect

import collector as base   # the Binance collector: Parquet sink, Dedupe, Stats, CsvLog...
from collector import COMMON, F64, I64, LF64, json_loads, ms_to_us, now_us, utc_iso

log = logging.getLogger("venues")

# ============================================================================ table schemas
STR = pa.string()
VENUE_SCHEMAS = {
    "bbo": pa.schema(COMMON + [
        ("seq", I64), ("bid_px", F64), ("bid_qty", F64), ("ask_px", F64), ("ask_qty", F64)]),
    "trade": pa.schema(COMMON + [
        ("trade_id", STR), ("price", F64), ("qty", F64), ("taker_side", STR)]),
    "book": pa.schema(COMMON + [
        ("kind", STR), ("seq", I64), ("prev_seq", I64), ("checksum", I64),
        ("bid_px", LF64), ("bid_qty", LF64), ("ask_px", LF64), ("ask_qty", LF64)]),
    "book5": pa.schema(COMMON + [
        ("seq", I64), ("bid_px", LF64), ("bid_qty", LF64), ("ask_px", LF64), ("ask_qty", LF64)]),
    "liquidation": pa.schema(COMMON + [
        ("instrument", STR), ("side", STR), ("price", F64), ("qty", F64)]),
    # perpetuals: funding rate and, when sent, mark / index price. Bybit sends only the
    # fields that changed, so empty values mean "unchanged": fill them forward when reading.
    "funding": pa.schema(COMMON + [
        ("funding_rate", F64), ("next_funding_time", I64), ("mark_px", F64), ("index_px", F64)]),
}
# make them known to the shared Parquet writer, and mark the rare streams as quiet
base.SCHEMAS.update(VENUE_SCHEMAS)
base.SPARSE_STREAMS.update({"liquidation", "funding"})


def _f(v):
    return None if v is None or v == "" else float(v)


def _levels(levels):
    """[[price, qty, ...], ...] (text) -> ([prices], [quantities]); extra fields ignored."""
    return [float(x[0]) for x in levels], [float(x[1]) for x in levels]


def _iso_us(text: str) -> int:
    """'2026-12-01T16:00:00.123456789Z' (UTC) -> microseconds since 1970."""
    head, _, frac = text.rstrip("Z").partition(".")
    whole = datetime.fromisoformat(head).replace(tzinfo=timezone.utc)
    return int(whole.timestamp()) * 1_000_000 + int((frac + "000000")[:6])


# ============================================================================ parsers
# Each parser takes one decoded message and returns a list of (stream, row, key).
# `row` holds only the venue-specific columns; the common ones are added by the feed.
# `key` identifies the event (duplicates between copies are dropped); None = always keep.

def parse_bybit(m: dict):
    topic = m.get("topic", "")
    out = []
    if topic.startswith("orderbook.1."):
        d = m["data"]
        bp, bq = _levels(d["b"])
        ap, aq = _levels(d["a"])
        out.append(("bbo", {"ts_exchange": ms_to_us(m.get("ts")), "seq": d.get("u"),
                            "bid_px": bp[0] if bp else None, "bid_qty": bq[0] if bq else None,
                            "ask_px": ap[0] if ap else None, "ask_qty": aq[0] if aq else None},
                    ("bbo", d.get("u"))))
    elif topic.startswith("orderbook."):
        d = m["data"]
        bp, bq = _levels(d["b"])
        ap, aq = _levels(d["a"])
        # u = update id, +1 at every change (u == 1: Bybit restarted the book, a fresh
        # snapshot follows). Bybit sends no checksum.
        out.append(("book", {"ts_exchange": ms_to_us(m.get("ts")), "kind": m["type"],
                             "seq": d.get("u"), "prev_seq": None, "checksum": None,
                             "bid_px": bp, "bid_qty": bq, "ask_px": ap, "ask_qty": aq},
                    (m["type"], d.get("u"))))
    elif topic.startswith("publicTrade."):
        for t in m["data"]:
            out.append(("trade", {"ts_exchange": ms_to_us(t["T"]), "trade_id": str(t["i"]),
                                  "price": _f(t["p"]), "qty": _f(t["v"]),
                                  "taker_side": t["S"].lower()}, t["i"]))
    elif topic.startswith("tickers."):
        d = m["data"]
        out.append(("funding", {"ts_exchange": ms_to_us(m.get("ts")),
                                "funding_rate": _f(d.get("fundingRate")),
                                "next_funding_time": ms_to_us(d.get("nextFundingTime") or None),
                                "mark_px": _f(d.get("markPrice")), "index_px": _f(d.get("indexPrice"))},
                    None))
    elif topic.startswith("allLiquidation."):
        for t in m["data"]:
            out.append(("liquidation", {"ts_exchange": ms_to_us(t["T"]), "instrument": t["s"],
                                        "side": t["S"].lower(), "price": _f(t["p"]), "qty": _f(t["v"])},
                        (t["T"], t["S"], t["v"], t["p"])))
    return out


def parse_okx(m: dict):
    arg = m.get("arg", {})
    ch = arg.get("channel")
    out = []
    for d in m.get("data", []):
        if ch == "books":
            bp, bq = _levels(d["bids"])
            ap, aq = _levels(d["asks"])
            # seqId / prevSeqId link the messages: a break means a lost change. OKX's
            # checksum field is stored, but as of Dec 2026 OKX always sends 0 there.
            out.append(("book", {"ts_exchange": ms_to_us(d.get("ts")), "kind": m.get("action"),
                                 "seq": d.get("seqId"), "prev_seq": d.get("prevSeqId"),
                                 "checksum": d.get("checksum"),
                                 "bid_px": bp, "bid_qty": bq, "ask_px": ap, "ask_qty": aq},
                        (m.get("action"), d.get("seqId"))))
        elif ch == "books5":
            bp, bq = _levels(d["bids"])
            ap, aq = _levels(d["asks"])
            out.append(("book5", {"ts_exchange": ms_to_us(d.get("ts")), "seq": d.get("seqId"),
                                  "bid_px": bp, "bid_qty": bq, "ask_px": ap, "ask_qty": aq},
                        ("book5", d.get("seqId"), d.get("ts"))))
        elif ch == "bbo-tbt":
            bp, bq = _levels(d["bids"])
            ap, aq = _levels(d["asks"])
            out.append(("bbo", {"ts_exchange": ms_to_us(d.get("ts")), "seq": d.get("seqId"),
                                "bid_px": bp[0] if bp else None, "bid_qty": bq[0] if bq else None,
                                "ask_px": ap[0] if ap else None, "ask_qty": aq[0] if aq else None},
                        ("bbo", d.get("seqId"), d.get("ts"))))
        elif ch == "trades":
            out.append(("trade", {"ts_exchange": ms_to_us(d["ts"]), "trade_id": str(d["tradeId"]),
                                  "price": _f(d["px"]), "qty": _f(d["sz"]),
                                  "taker_side": d["side"]}, d["tradeId"]))
        elif ch == "funding-rate":
            out.append(("funding", {"ts_exchange": ms_to_us(d.get("ts")),
                                    "funding_rate": _f(d.get("fundingRate")),
                                    "next_funding_time": ms_to_us(d.get("fundingTime") or None),
                                    "mark_px": None, "index_px": None},
                        ("funding", d.get("ts"), d.get("fundingRate"))))
        elif ch == "liquidation-orders":
            # all perpetuals come on this channel: keep only BTC-USDT (qty is in contracts)
            if not str(d.get("instId", "")).startswith("BTC-USDT"):
                continue
            for x in d.get("details", []):
                out.append(("liquidation", {"ts_exchange": ms_to_us(x["ts"]), "instrument": d["instId"],
                                            "side": x["side"], "price": _f(x.get("bkPx")),
                                            "qty": _f(x.get("sz"))},
                            (x["ts"], x["side"], x.get("sz"), x.get("bkPx"))))
    return out


def parse_bitget(m: dict):
    ch = m.get("arg", {}).get("channel")
    out = []
    for d in m.get("data", []):
        if ch == "books1":
            bp, bq = _levels(d["bids"])
            ap, aq = _levels(d["asks"])
            out.append(("bbo", {"ts_exchange": ms_to_us(d.get("ts")), "seq": d.get("seq"),
                                "bid_px": bp[0] if bp else None, "bid_qty": bq[0] if bq else None,
                                "ask_px": ap[0] if ap else None, "ask_qty": aq[0] if aq else None},
                        ("bbo", d.get("seq"), d.get("ts"))))
        elif ch == "trade":
            out.append(("trade", {"ts_exchange": ms_to_us(d["ts"]), "trade_id": str(d["tradeId"]),
                                  "price": _f(d["price"]), "qty": _f(d["size"]),
                                  "taker_side": d["side"]}, d["tradeId"]))
    return out


def parse_coinbase(m: dict):
    t = m.get("type")
    if t == "ticker":
        # Coinbase sends the ticker after each trade, so this best bid/ask is trade-driven
        return [("bbo", {"ts_exchange": _iso_us(m["time"]) if m.get("time") else None,
                         "seq": m.get("sequence"),
                         "bid_px": _f(m.get("best_bid")), "bid_qty": _f(m.get("best_bid_size")),
                         "ask_px": _f(m.get("best_ask")), "ask_qty": _f(m.get("best_ask_size"))},
                 ("bbo", m.get("sequence")))]
    if t in ("match", "last_match"):
        # Coinbase gives the MAKER side: the taker is on the other side
        taker = "buy" if m["side"] == "sell" else "sell"
        return [("trade", {"ts_exchange": _iso_us(m["time"]), "trade_id": str(m["trade_id"]),
                           "price": _f(m["price"]), "qty": _f(m["size"]), "taker_side": taker},
                 m["trade_id"])]
    return []


def parse_kraken(m: dict):
    ch = m.get("channel")
    out = []
    for d in m.get("data", []) if isinstance(m.get("data"), list) else []:
        if ch == "ticker":
            # Kraken's ticker has no exchange time: only ts_local orders these rows
            out.append(("bbo", {"ts_exchange": None, "seq": None,
                                "bid_px": _f(d.get("bid")), "bid_qty": _f(d.get("bid_qty")),
                                "ask_px": _f(d.get("ask")), "ask_qty": _f(d.get("ask_qty"))}, None))
        elif ch == "trade":
            out.append(("trade", {"ts_exchange": _iso_us(d["timestamp"]), "trade_id": str(d["trade_id"]),
                                  "price": _f(d["price"]), "qty": _f(d["qty"]),
                                  "taker_side": d["side"]}, d["trade_id"]))
    return out


def parse_hyperliquid(m: dict):
    ch = m.get("channel")
    if ch == "bbo":
        d = m["data"]
        bid, ask = (d.get("bbo") or [None, None])[:2]
        return [("bbo", {"ts_exchange": ms_to_us(d.get("time")), "seq": None,
                         "bid_px": _f(bid["px"]) if bid else None, "bid_qty": _f(bid["sz"]) if bid else None,
                         "ask_px": _f(ask["px"]) if ask else None, "ask_qty": _f(ask["sz"]) if ask else None},
                 ("bbo", d.get("time"), bid and bid["px"], ask and ask["px"]))]
    if ch == "trades":
        # side "B" = the taker bought, "A" = the taker sold
        return [("trade", {"ts_exchange": ms_to_us(t["time"]), "trade_id": str(t["tid"]),
                           "price": _f(t["px"]), "qty": _f(t["sz"]),
                           "taker_side": "buy" if t["side"] == "B" else "sell"}, t["tid"])
                for t in m["data"]]
    return []


PARSERS = {"bybit": parse_bybit, "okx": parse_okx, "bitget": parse_bitget,
           "coinbase": parse_coinbase, "kraken": parse_kraken, "hyperliquid": parse_hyperliquid}


# ============================================================================ one venue connection
class VenueFeed:
    """One WebSocket connection to one venue, with its subscriptions; reopened when it drops.

    Unlike Binance there is no 24 h rotation: if a venue closes the connection we simply
    reconnect, and venues with a deep book send a fresh snapshot on every new subscription.
    """

    def __init__(self, cfg: dict, app: "VenuesCollector", copy: int = 1):
        self.name = cfg["name"] if cfg.get("copies", 1) == 1 else f"{cfg['name']}#{copy}"
        self.venue = cfg["venue"]
        self.symbol = cfg.get("symbol", "BTC")
        self.url = cfg["url"]
        self.subscribe = cfg["subscribe"]          # list of messages to send after connecting
        self.ping = cfg.get("ping")                # text to send every `ping_every` s (or None)
        self.ping_every = cfg.get("ping_every", 20)
        self.parse = PARSERS[cfg["parser"]]
        self.streams = cfg["streams"]              # stream names this feed should deliver
        self.app = app
        self.snapshot_url = None                   # (used by the Binance code; not here)

    def expected_keys(self):
        return [(self.venue, s) for s in self.streams]

    def _handle(self, raw, ts_local: int, conn_id: str) -> None:
        try:
            m = json_loads(raw)
        except Exception:
            return                                  # e.g. a plain "pong"
        if not isinstance(m, dict):
            return
        for stype, fields, key in self.parse(m):
            stream_key = (self.venue, stype)
            if key is not None and not self.app.dedupe.is_new(stream_key, key):
                self.app.stats.dupes[stream_key] += 1
                continue
            row = {"ts_local": ts_local, "venue": self.venue, "symbol": self.symbol,
                   "conn_id": conn_id} | fields
            self.app.sink.add(self.venue, stype, row)
            self.app.stats.hit(stream_key, ts_local)

    async def _pinger(self, ws):
        while True:
            await asyncio.sleep(self.ping_every)
            await ws.send(self.ping)

    async def _connection(self) -> None:
        a = self.app
        conn_id = uuid.uuid4().hex[:8]
        opened = now_us()
        n_msgs, last_msg = 0, opened
        reason = "closed"
        pinger = None
        try:
            async with connect(self.url, ping_interval=20, ping_timeout=60,
                               open_timeout=15, max_size=2**23) as ws:
                for msg in self.subscribe:
                    await ws.send(json.dumps(msg))
                a.conn_log.write(utc_iso(now_us()), "open", self.name, conn_id, "")
                log.info("[%s] connected %s", self.name, conn_id)
                if self.ping:
                    pinger = asyncio.create_task(self._pinger(ws))
                while True:
                    raw = await asyncio.wait_for(ws.recv(), timeout=a.silence_timeout)
                    ts_local = now_us()            # FIRST thing: the exact arrival time
                    self._handle(raw, ts_local, conn_id)
                    n_msgs += 1
                    last_msg = ts_local
        except asyncio.CancelledError:
            reason = "closed by us (shutdown)"
            raise
        except asyncio.TimeoutError:
            reason = f"silent > {a.silence_timeout}s"
        except Exception as e:
            reason = f"{type(e).__name__}: {e}"[:300]
        finally:
            if pinger:
                pinger.cancel()
            t = now_us()
            detail = (f"{reason} | lasted {(t - opened) / 1e6:.0f}s | {n_msgs} msgs"
                      f" | silent for {(t - last_msg) / 1e6:.1f}s")
            a.conn_log.write(utc_iso(t), "close", self.name, conn_id, detail)
            log.warning("[%s] connection %s ended: %s", self.name, conn_id, detail)

    async def run(self) -> None:
        """Keep the connection open; after a drop, wait 1, 2, 4... up to 60 s and reconnect."""
        backoff = 1.0
        while True:
            started = time.monotonic()
            await self._connection()
            if time.monotonic() - started > 60:
                backoff = 1.0
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 60)


# ============================================================================ the program
class VenuesCollector(base.Collector):
    """The Binance Collector with venue feeds instead of Binance feeds.

    Inherited unchanged: writing to disk every minute, health.csv, loop.csv, shutdown.
    Added: disk.csv, one row per hour with the free disk space.
    """

    def __init__(self, cfg: dict):
        super().__init__(cfg | {"feeds": [], "clock_url": None})
        self.feeds = [VenueFeed(f, self, copy=i + 1)
                      for f in cfg["feeds"] for i in range(f.get("copies", 1))]
        self.disk_log = base.CsvLog(self.log_dir / "disk.csv", ["ts_utc", "free_gb"])

    async def disk(self):
        """Every hour: free disk space (the data of all collectors shares this disk)."""
        while True:
            self.disk_log.write(utc_iso(now_us()), f"{shutil.disk_usage(self.data_dir).free / 1e9:.2f}")
            await asyncio.sleep(3600)

    async def run(self):
        disk_task = asyncio.create_task(self.disk())
        try:
            await super().run()
        finally:
            disk_task.cancel()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="venues.yaml")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    try:
        import uvloop
        run = uvloop.run
    except ImportError:
        run = asyncio.run
    run(VenuesCollector(cfg).run())


if __name__ == "__main__":
    main()
