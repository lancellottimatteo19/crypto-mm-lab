"""Recorder for Deribit BTC options (service raven-deribit).

Runs as its own service, next to the Binance and venues collectors, so a problem here
never touches their data. It reuses the Binance collector's building blocks (Parquet
writing, duplicate filter, health counters, CSV logs) from collector.py.

Built for a volatility study (implied vs realised): an implied-volatility surface every
second, the option trades, the BTC index and the DVOL index. Public data only, no account.

WHAT IS STORED (venue=deribit, one table per stream)
    opt_ticker   one row per option ticker update (Deribit sends at most one per second
                 per option): best bid/ask, bid/ask/mark implied vol, greeks, the
                 underlying price used for the vol, open interest. Deribit's incremental
                 channel sends only the fields that changed; we merge them, so every row
                 is complete and needs no filling when read.
    opt_mark     mark price and mark implied vol of the WHOLE chain, written every
                 `mark_every_s` seconds (a light backup surface, all strikes).
    opt_trade    every option trade: price, size (BTC), taker side, trade implied vol.
    index        the Deribit BTC/USD price index (what options settle on).
    dvol         the DVOL index (30-day implied volatility of BTC, in vol points).
    instruments  the list of BTC options (strike, expiry, call/put), saved once a day.

Option prices (bid, ask, mark, trade price) are in BTC, as Deribit quotes them;
multiply by the underlying price for USD. Sizes are in BTC.

Every row has `ts_local` (arrival time on our server, microseconds UTC) and `ts_exchange`
(Deribit's own timestamp, microseconds UTC). `symbol` is the instrument name, e.g.
BTC-27MAR26-100000-C.

USAGE
    python deribit_options.py --config deribit.yaml
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import signal
import time
import uuid
from math import erf, log as ln, sqrt

import pyarrow as pa
import yaml
from websockets.asyncio.client import connect

import collector as base   # the Binance collector: Parquet sink, Dedupe, Stats, CsvLog...
from collector import COMMON, F64, I64, US_PER_HOUR, json_loads, ms_to_us, now_us, utc_iso

log = logging.getLogger("deribit")

VENUE = "deribit"
STR, BOOL = pa.string(), pa.bool_()

# ============================================================================ table schemas
SCHEMAS = {
    "opt_ticker": pa.schema(COMMON + [
        ("update", STR),              # "snapshot" (full ticker) or "change" (merged)
        ("state", STR),               # open / closed / ...
        ("bid_px", F64), ("bid_qty", F64), ("ask_px", F64), ("ask_qty", F64),
        ("mark_px", F64), ("last_px", F64),
        ("bid_iv", F64), ("ask_iv", F64), ("mark_iv", F64),          # in % (50.0 = 50 %)
        ("delta", F64), ("gamma", F64), ("vega", F64), ("theta", F64), ("rho", F64),
        ("underlying_px", F64), ("underlying_index", STR),           # future (or index) used for the vol
        ("index_px", F64), ("interest_rate", F64), ("open_interest", F64),
        ("est_delivery_px", F64)]),
    "opt_mark": pa.schema(COMMON + [("mark_px", F64), ("mark_iv", F64)]),
    "opt_trade": pa.schema(COMMON + [
        ("trade_id", STR), ("trade_seq", I64), ("price", F64), ("qty", F64),
        ("taker_side", STR), ("iv", F64), ("mark_px", F64), ("index_px", F64),
        ("block_trade", BOOL), ("liquidation", STR)]),
    "index": pa.schema(COMMON + [("price", F64)]),
    "dvol": pa.schema(COMMON + [("dvol", F64)]),
    "instruments": pa.schema(COMMON + [
        ("option_type", STR), ("strike", F64), ("expiry_ts", I64), ("creation_ts", I64),
        ("tick_size", F64), ("contract_size", F64), ("min_trade_amount", F64),
        ("is_active", BOOL)]),
}
# make them known to the shared Parquet writer, and mark the rare streams as quiet
base.SCHEMAS.update(SCHEMAS)
base.SPARSE_STREAMS.update({"opt_trade", "instruments", "opt_mark"})


def _f(v):
    return None if v is None else float(v)


# ============================================================================ parsing
# Fields of the ticker that we keep: Deribit name -> our column name.
TICKER_FIELDS = {
    "state": "state", "best_bid_price": "bid_px", "best_bid_amount": "bid_qty",
    "best_ask_price": "ask_px", "best_ask_amount": "ask_qty", "mark_price": "mark_px",
    "last_price": "last_px", "bid_iv": "bid_iv", "ask_iv": "ask_iv", "mark_iv": "mark_iv",
    "underlying_price": "underlying_px", "underlying_index": "underlying_index",
    "index_price": "index_px", "interest_rate": "interest_rate",
    "open_interest": "open_interest", "estimated_delivery_price": "est_delivery_px",
}
GREEKS = ("delta", "gamma", "vega", "theta", "rho")
TEXT_COLUMNS = {"state", "underlying_index"}


class TickerBook:
    """The latest full ticker of every option, rebuilt from Deribit's incremental channel.

    The first message after subscribing is the full ticker ("snapshot"); the next ones
    hold only the fields that changed ("change"). We keep the full picture per option and
    turn every message into a complete row.
    """

    def __init__(self):
        self.state: dict[str, dict] = {}

    def forget(self, instrument: str) -> None:
        """Called on (re)subscribe: the next message must be a fresh snapshot."""
        self.state.pop(instrument, None)

    def apply(self, d: dict) -> tuple[dict, tuple]:
        """One ticker message -> (row fields, duplicate key)."""
        name = d["instrument_name"]
        # The docs say `type` may be missing: then the first message we see is the snapshot.
        kind = d.get("type") or ("change" if name in self.state else "snapshot")
        cur = {} if kind == "snapshot" else self.state.setdefault(name, {})
        for src, dst in TICKER_FIELDS.items():
            if src in d:
                v = d[src]
                cur[dst] = v if dst in TEXT_COLUMNS or v is None else float(v)
        for g in GREEKS:
            if g in d.get("greeks", {}):
                cur[g] = _f(d["greeks"][g])
        self.state[name] = cur
        ts = ms_to_us(d["timestamp"])
        return {"ts_exchange": ts, "symbol": name, "update": kind} | cur, (name, ts)


def parse_trades(data: list) -> list[tuple[str, dict, object]]:
    """trades.option.BTC.* : a list of trades of any option (legs of combos included)."""
    out = []
    for t in data:
        out.append(("opt_trade", {
            "ts_exchange": ms_to_us(t["timestamp"]), "symbol": t["instrument_name"],
            "trade_id": str(t["trade_id"]), "trade_seq": t.get("trade_seq"),
            "price": _f(t["price"]), "qty": _f(t["amount"]),
            "taker_side": t.get("direction"), "iv": _f(t.get("iv")),
            "mark_px": _f(t.get("mark_price")), "index_px": _f(t.get("index_price")),
            "block_trade": bool(t.get("block_trade_id")), "liquidation": t.get("liquidation"),
        }, str(t["trade_id"])))
    return out


def parse_marks(data: list) -> dict[str, tuple[int, float, float]]:
    """markprice.options.btc_usd : the whole chain -> {instrument: (ts_us, mark_px, mark_iv)}."""
    return {m["instrument_name"]: (ms_to_us(m["timestamp"]), float(m["mark_price"]), float(m["iv"]))
            for m in data}


def parse_index(d: dict) -> tuple[str, dict, object]:
    """deribit_price_index.btc_usd"""
    ts = ms_to_us(d["timestamp"])
    return "index", {"ts_exchange": ts, "symbol": d.get("index_name", "btc_usd"),
                     "price": float(d["price"])}, ts


def parse_dvol(d: dict) -> tuple[str, dict, object]:
    """deribit_volatility_index.btc_usd"""
    ts = ms_to_us(d["timestamp"])
    return "dvol", {"ts_exchange": ts, "symbol": d.get("index_name", "btc_usd"),
                    "dvol": float(d["volatility"])}, ts


def parse_instrument(i: dict) -> dict:
    """One entry of public/get_instruments -> row fields."""
    return {"ts_exchange": None, "symbol": i["instrument_name"], "option_type": i.get("option_type"),
            "strike": _f(i.get("strike")), "expiry_ts": ms_to_us(i.get("expiration_timestamp")),
            "creation_ts": ms_to_us(i.get("creation_timestamp")), "tick_size": _f(i.get("tick_size")),
            "contract_size": _f(i.get("contract_size")),
            "min_trade_amount": _f(i.get("min_trade_amount")), "is_active": i.get("is_active")}


# ============================================================================ which strikes to record
US_PER_YEAR = 365 * 24 * 3600 * 1_000_000


def forward_delta(forward: float, strike: float, years: float, vol: float, is_call: bool) -> float:
    """Black-76 delta of an option on the forward (no discounting; rates are ~0 on Deribit).

    Used only to CHOOSE strikes, so small differences with Deribit's own delta (which
    also accounts for the premium being paid in BTC) do not matter.
    """
    if years <= 0 or vol <= 0:
        itm = forward > strike if is_call else forward < strike
        return (1.0 if itm else 0.0) * (1 if is_call else -1)
    d1 = (ln(forward / strike) + 0.5 * vol * vol * years) / (vol * sqrt(years))
    n = 0.5 * (1 + erf(d1 / sqrt(2)))
    return n if is_call else n - 1


def select_strikes(instruments: dict[str, dict], marks: dict[str, tuple], forwards: dict[int, float],
                   index_px: float, now_us: int, max_days: float, delta_min: float,
                   delta_max: float) -> set[str]:
    """Options with expiry within `max_days` and delta_min <= |delta| <= delta_max.

    instruments: {name: row of the instruments table}
    marks:       {name: (ts, mark_px, mark_iv)} from the whole-chain mark channel
    forwards:    {expiry_ts: underlying price of that expiry}, from tickers already received;
                 when missing, the index price is used (close enough to choose strikes).
    """
    chosen = set()
    for name, info in instruments.items():
        expiry, strike = info.get("expiry_ts"), info.get("strike")
        if not expiry or not strike or name not in marks:
            continue
        years = (expiry - now_us) / US_PER_YEAR
        if years <= 0 or years * 365 > max_days:
            continue
        iv = marks[name][2]
        iv = iv / 100 if iv > 5 else iv        # accept both 0.5 and 50 for 50 %
        fwd = forwards.get(expiry) or index_px
        delta = forward_delta(fwd, strike, years, iv, info.get("option_type") == "call")
        if delta_min <= abs(delta) <= delta_max:
            chosen.add(name)
    return chosen


# ============================================================================ the recorder
FIXED_CHANNELS = {
    "markprice.options.btc_usd": "marks",          # mark price + mark vol of every option
    "trades.option.BTC.100ms": "trades",           # every option trade
    "deribit_price_index.btc_usd": "index",
    "deribit_volatility_index.btc_usd": "dvol",
}


class _Streams:
    """What the health check expects to see (base.Collector.health reads `feeds`)."""

    def expected_keys(self):
        return [(VENUE, s) for s in SCHEMAS]


class DeribitRecorder(base.Collector):
    """One WebSocket connection to Deribit, reopened when it drops.

    Inherited unchanged from the Binance collector: writing to disk every minute,
    health.csv, loop.csv, the disk-space alert and the final write on shutdown.
    """

    def __init__(self, cfg: dict):
        super().__init__(cfg | {"feeds": [], "clock_url": None})
        self.feeds = [_Streams()]
        self.url = cfg.get("url", "wss://www.deribit.com/ws/api/v2")
        self.max_days = cfg.get("max_days", 92)
        self.delta_min = cfg.get("delta_min", 0.05)
        self.delta_max = cfg.get("delta_max", 0.95)
        self.reselect_every = cfg.get("reselect_every_s", 3600)
        self.mark_every = cfg.get("mark_every_s", 60)
        self.heartbeat = cfg.get("heartbeat_s", 30)
        self.batch = cfg.get("subscribe_batch", 100)
        # ---- market state
        self.tickers = TickerBook()
        self.instruments: dict[str, dict] = {}       # name -> instruments row
        self.instruments_at = 0                      # when the list was last fetched (us)
        self.marks: dict[str, tuple] = {}            # name -> (ts_exchange, mark_px, mark_iv, ts_local)
        self.forwards: dict[int, float] = {}         # expiry_ts -> latest underlying price
        self.index_px: float | None = None
        self.last_trade_ms: int | None = None        # newest trade seen (for the backfill)
        self.unknown_seen = False                    # an option not in our list appeared
        # ---- connection state
        self.ws = None
        self.conn_id = ""
        self.subscribed: set[str] = set()            # options whose ticker we receive
        self.select_day = None                       # UTC day of the last selection
        self.rpc_id = 0
        self.waiting: dict[int, asyncio.Future] = {}
        self.sub_log = base.CsvLog(self.log_dir / "selection.csv",
                                   ["ts_utc", "chosen", "added", "removed", "subscribed"])

    # ---------------------------------------------------------------- storing
    def _store(self, stype: str, fields: dict, key, ts_local: int, conn_id: str) -> None:
        stream_key = (VENUE, stype)
        if key is not None and not self.dedupe.is_new(stream_key, key):
            self.stats.dupes[stream_key] += 1
            return
        self.sink.add(VENUE, stype, {"ts_local": ts_local, "venue": VENUE, "conn_id": conn_id} | fields)
        self.stats.hit(stream_key, ts_local)

    # ---------------------------------------------------------------- one message
    def _handle(self, raw, ts_local: int) -> None:
        m = json_loads(raw)
        if "id" in m and m["id"] in self.waiting:            # answer to one of our requests
            fut = self.waiting.pop(m["id"])
            if not fut.done():
                fut.set_result(m)
            return
        method = m.get("method")
        if method == "heartbeat":
            if m.get("params", {}).get("type") == "test_request":   # Deribit asks "still there?"
                asyncio.get_running_loop().create_task(self._send("public/test", {}))
            return
        if method != "subscription":
            return
        channel, data = m["params"]["channel"], m["params"]["data"]
        cid = self.conn_id
        if channel.startswith("incremental_ticker."):
            row, key = self.tickers.apply(data)
            self._store("opt_ticker", row, key, ts_local, cid)
            info = self.instruments.get(row["symbol"])
            if info and row.get("underlying_px"):
                self.forwards[info["expiry_ts"]] = row["underlying_px"]
        elif channel == "markprice.options.btc_usd":
            for name, (ts, px, iv) in parse_marks(data).items():
                self.marks[name] = (ts, px, iv, ts_local)
                if name not in self.instruments:
                    self.unknown_seen = True
        elif channel.startswith("trades."):
            for stype, row, key in parse_trades(data):
                self._store(stype, row, key, ts_local, cid)
            self.last_trade_ms = max([self.last_trade_ms or 0] + [t["timestamp"] for t in data])
        elif channel == "deribit_price_index.btc_usd":
            stype, row, key = parse_index(data)
            self.index_px = row["price"]
            self._store(stype, row, key, ts_local, cid)
        elif channel == "deribit_volatility_index.btc_usd":
            stype, row, key = parse_dvol(data)
            self._store(stype, row, key, ts_local, cid)

    # ---------------------------------------------------------------- requests to Deribit
    async def _send(self, method: str, params: dict) -> int:
        self.rpc_id += 1
        await self.ws.send(json.dumps({"jsonrpc": "2.0", "id": self.rpc_id,
                                       "method": method, "params": params}))
        return self.rpc_id

    async def _call(self, method: str, params: dict, timeout: float = 15):
        """Send a request and wait for its answer (read by the receiving loop)."""
        fut = asyncio.get_running_loop().create_future()
        rid = self.rpc_id + 1
        self.waiting[rid] = fut
        await self._send(method, params)
        try:
            answer = await asyncio.wait_for(fut, timeout)
        finally:
            self.waiting.pop(rid, None)
        if "error" in answer:
            raise RuntimeError(f"{method}: {answer['error']}")
        return answer["result"]

    async def _subscribe(self, channels: list[str], unsubscribe: bool = False) -> None:
        method = "public/unsubscribe" if unsubscribe else "public/subscribe"
        for i in range(0, len(channels), self.batch):
            await self._call(method, {"channels": channels[i:i + self.batch]})

    # ---------------------------------------------------------------- jobs while connected
    async def _load_instruments(self) -> None:
        """public/get_instruments has a low rate limit: called at start, daily, and when a
        new option appears (at most every 30 min)."""
        result = await self._call("public/get_instruments",
                                  {"currency": "BTC", "kind": "option", "expired": False}, timeout=30)
        t = now_us()
        self.instruments = {}
        for i in result:
            row = parse_instrument(i)
            self.instruments[row["symbol"]] = row
            self._store("instruments", row, None, t, "rest")
        self.instruments_at = t
        self.unknown_seen = False
        log.info("instruments: %d BTC options", len(self.instruments))

    async def _reselect(self) -> None:
        """Choose the options to follow and (un)subscribe the difference."""
        t = now_us()
        chosen = select_strikes(self.instruments, self.marks, self.forwards, self.index_px, t,
                                self.max_days, self.delta_min, self.delta_max)
        day = utc_iso(t)[:10]
        alive = {n for n in self.subscribed
                 if (self.instruments.get(n) or {}).get("expiry_ts", 0) > t}
        # options that left the band stay until the end of the UTC day
        wanted = chosen | alive if day == self.select_day else chosen
        self.select_day = day
        add, drop = sorted(wanted - self.subscribed), sorted(self.subscribed - wanted)
        if drop:
            await self._subscribe([f"incremental_ticker.{n}" for n in drop], unsubscribe=True)
            self.subscribed -= set(drop)
        for n in add:
            self.tickers.forget(n)               # its first message will be a snapshot
        if add:
            await self._subscribe([f"incremental_ticker.{n}" for n in add])
            self.subscribed |= set(add)
        self.sub_log.write(utc_iso(t), len(chosen), len(add), len(drop), len(self.subscribed))
        log.info("selection: %d chosen, +%d -%d, following %d", len(chosen), len(add), len(drop),
                 len(self.subscribed))

    async def _backfill_trades(self, since_ms: int) -> None:
        """After a reconnection, fetch over REST the trades of the gap (duplicates are
        dropped by trade id). Rows get conn_id 'rest': their ts_local is NOT an arrival time."""
        start = since_ms
        for _ in range(20):                       # at most 20 000 trades
            r = await self._call("public/get_last_trades_by_currency_and_time",
                                 {"currency": "BTC", "kind": "option", "start_timestamp": start,
                                  "end_timestamp": int(time.time() * 1000), "count": 1000,
                                  "sorting": "asc"})
            t = now_us()
            for stype, row, key in parse_trades(r.get("trades", [])):
                self._store(stype, row, key, t, "rest")
            if not r.get("has_more") or not r.get("trades"):
                break
            start = r["trades"][-1]["timestamp"]

    async def _session(self) -> None:
        """Everything done once per connection, then the periodic jobs."""
        await self._call("public/set_heartbeat", {"interval": self.heartbeat})
        if not self.instruments or now_us() - self.instruments_at > 20 * US_PER_HOUR:
            await self._load_instruments()
        gap_from = self.last_trade_ms
        await self._subscribe(list(FIXED_CHANNELS))
        if gap_from:
            await self._backfill_trades(gap_from)
        for _ in range(30):                       # wait for the first marks and index price
            if self.marks and self.index_px:
                break
            await asyncio.sleep(1)
        await self._reselect()
        next_select = time.time() // self.reselect_every * self.reselect_every + self.reselect_every
        while True:
            await asyncio.sleep(max(1.0, next_select - time.time()))
            next_select += self.reselect_every
            if self.unknown_seen and now_us() - self.instruments_at > 1800 * 1_000_000:
                await self._load_instruments()
            elif now_us() - self.instruments_at > 24 * US_PER_HOUR:
                await self._load_instruments()
            await self._reselect()

    async def mark_writer(self) -> None:
        """Every `mark_every_s`: one row per option with its latest mark price and vol."""
        while True:
            await asyncio.sleep(self.mark_every)
            for name, (ts, px, iv, ts_local) in list(self.marks.items()):
                self._store("opt_mark", {"ts_exchange": ts, "symbol": name, "mark_px": px,
                                         "mark_iv": iv}, (name, ts), ts_local, "marks")

    async def _connection(self) -> None:
        self.conn_id = conn_id = uuid.uuid4().hex[:8]
        opened = now_us()
        n_msgs, last_msg, reason = 0, opened, "closed"
        session = None
        try:
            async with connect(self.url, ping_interval=20, ping_timeout=60,
                               open_timeout=15, max_size=2**24) as ws:
                self.ws = ws
                self.subscribed = set()
                self.conn_log.write(utc_iso(now_us()), "open", "deribit", conn_id, "")
                log.info("[deribit] connected %s", conn_id)
                session = asyncio.create_task(self._session())
                while True:
                    raw = await asyncio.wait_for(ws.recv(), timeout=self.silence_timeout)
                    ts_local = now_us()            # FIRST thing: the exact arrival time
                    self._handle(raw, ts_local)
                    n_msgs += 1
                    last_msg = ts_local
                    if session.done():             # setup or a periodic job failed
                        session.result()           # raises its error -> reconnect
        except asyncio.CancelledError:
            reason = "closed by us (shutdown)"
            raise
        except asyncio.TimeoutError:
            reason = f"silent > {self.silence_timeout}s"
        except Exception as e:
            reason = f"{type(e).__name__}: {e}"[:300]
        finally:
            if session:
                session.cancel()
            for fut in self.waiting.values():
                fut.cancel()
            self.waiting.clear()
            self.ws = None
            t = now_us()
            detail = (f"{reason} | lasted {(t - opened) / 1e6:.0f}s | {n_msgs} msgs"
                      f" | silent for {(t - last_msg) / 1e6:.1f}s")
            self.conn_log.write(utc_iso(t), "close", "deribit", conn_id, detail)
            log.warning("[deribit] connection %s ended: %s", conn_id, detail)

    async def connection_loop(self) -> None:
        """Keep the connection open; after a drop, wait 1, 2, 4... up to 60 s and reconnect."""
        backoff = 1.0
        while True:
            started = time.monotonic()
            await self._connection()
            if time.monotonic() - started > 60:
                backoff = 1.0
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 60)

    async def run(self):
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for s in (signal.SIGINT, signal.SIGTERM):   # Ctrl+C, or systemd saying "stop"
            loop.add_signal_handler(s, stop.set)
        jobs = [self.connection_loop(), self.mark_writer(), self.flusher(), self.health(),
                self.loop_lag()]
        tasks = [asyncio.create_task(j) for j in jobs]
        log.info("deribit recorder started, data in %s", self.data_dir.resolve())
        await stop.wait()
        log.info("stopping: final write to disk")
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.sink.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="deribit.yaml")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    try:
        import uvloop
        run = uvloop.run
    except ImportError:
        run = asyncio.run
    run(DeribitRecorder(cfg).run())


if __name__ == "__main__":
    main()
