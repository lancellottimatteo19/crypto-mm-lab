"""Binance market-data collector (BTCUSDT spot + USD-M perpetual) -> Parquet files.

WHAT IT DOES
    Keeps WebSocket connections to Binance open. Every message becomes one table row;
    every `flush_seconds` the rows are written to Parquet files:
        data/venue=V/stream=S/date=YYYY-MM-DD/hour=HH/part-<ns>.parquet

KEY CHOICES (reasons in DECISIONS.md)
    1. Arrival time. `ts_local` is taken as soon as recv() returns the message, before
       the JSON is parsed. All timestamps are integer microseconds, UTC.
    2. Redundant copies. A feed can have `copies: 2`: two identical connections that
       are always open. If one drops, the other keeps delivering, so nothing is lost.
    3. Duplicates. With several connections the same event arrives more than once.
       Only the first copy is stored, recognised by its EXACT key (update id, trade
       id, ...). An event is never dropped just because a higher id arrived first:
       while two connections overlap, arrival order is not guaranteed.
    4. Rotation. Binance closes every connection after 24 h. At 23 h a new one is
       opened; the old one is closed only once the new one receives EVERY stream,
       plus a few seconds of overlap.
    5. Safe writes. A file appears through an atomic rename (never half-written).
       If a write fails, the rows stay in memory and are retried at the next flush.
    6. Light writes. Rows are kept as columns (one list per column), so turning them
       into a table is fast and barely pauses the receiving of messages.
    7. Order book. Raw depth diffs + REST snapshots are stored; the book is rebuilt
       later, in the research code, where gaps in the sequence are detected.
    8. Logs in logs/:
         connections.csv  every connection opened / closed, with the reason
         health.csv       every minute, per stream: messages, gaps, rows on disk
         clock.csv        offset between the server clock and Binance's clock
         loop.csv         internal delay of this program (tells network delays
                          apart from delays caused by the collector itself)
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import os
import shutil
import signal
import time
import urllib.request
import uuid
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml
from websockets.asyncio.client import connect

# orjson parses JSON 2-3x faster than the standard json module. It matters on the
# busiest connection (futures bookTicker, ~1,000 messages per second). If it is not
# installed, fall back to the standard module: same result, just slower.
try:
    import orjson
    json_loads = orjson.loads
except ImportError:
    json_loads = json.loads

log = logging.getLogger("collector")

# ============================================================================ constants

# Streams that are naturally quiet for long periods: no silence alert, and a new
# connection does not wait for them before it counts as "ready".
SPARSE_STREAMS = {"forceOrder"}

# Keys remembered per stream to recognise duplicates. 100,000 is about one minute of
# the busiest stream: far longer than any overlap between two connections.
SEEN_KEEP = 100_000

# Rows kept in memory while the disk keeps refusing writes (about 30 minutes of data).
# Beyond this, the oldest rows are dropped and counted as "lost".
MAX_PENDING_ROWS = 3_000_000

# Below this much free disk space, an alert goes to the log.
MIN_FREE_BYTES = 5 * 1024**3

US_PER_HOUR = 3_600_000_000


# ============================================================================ time helpers

def now_us() -> int:
    """Current time in microseconds since 1970-01-01 UTC."""
    return time.time_ns() // 1000


def ms_to_us(v) -> int | None:
    """Binance sends times in milliseconds; convert to microseconds."""
    return None if v is None else int(v) * 1000


def utc_iso(us: int) -> str:
    """Microseconds -> readable text, e.g. '2026-11-30T13:48:12.387+00:00'."""
    return datetime.fromtimestamp(us / 1e6, tz=timezone.utc).isoformat(timespec="milliseconds")


# ============================================================================ table schemas
# A schema tells Parquet which columns each table has and their types.

COMMON = [
    ("ts_local", pa.int64()),      # when WE received the message
    ("ts_exchange", pa.int64()),   # when Binance created it (empty for spot bookTicker)
    ("venue", pa.string()),        # binance_spot / binance_um
    ("symbol", pa.string()),       # BTCUSDT
    ("conn_id", pa.string()),      # which connection delivered it
]
F64, I64, LF64 = pa.float64(), pa.int64(), pa.list_(pa.float64())

SCHEMAS = {
    # best bid and best ask, on every change
    "bookTicker": pa.schema(COMMON + [
        ("update_id", I64), ("ts_transaction", I64),
        ("bid_px", F64), ("bid_qty", F64), ("ask_px", F64), ("ask_qty", F64)]),
    # trades
    "aggTrade": pa.schema(COMMON + [
        ("agg_id", I64), ("first_trade_id", I64), ("last_trade_id", I64),
        ("price", F64), ("qty", F64), ("trade_time", I64), ("is_buyer_maker", pa.bool_())]),
    # order-book changes every 100 ms: for each price, the new quantity (0 = level removed)
    "depth": pa.schema(COMMON + [
        ("first_update_id", I64), ("final_update_id", I64), ("prev_final_update_id", I64),
        ("ts_transaction", I64),
        ("bid_px", LF64), ("bid_qty", LF64), ("ask_px", LF64), ("ask_qty", LF64)]),
    # full picture of the book (1000 levels per side), taken over REST
    "depth_snapshot": pa.schema(COMMON + [
        ("ts_request", I64), ("last_update_id", I64),
        ("bid_px", LF64), ("bid_qty", LF64), ("ask_px", LF64), ("ask_qty", LF64)]),
    # mark price, index price and funding (perpetual only)
    "markPrice": pa.schema(COMMON + [
        ("mark_px", F64), ("index_px", F64), ("est_settle_px", F64),
        ("funding_rate", F64), ("next_funding_time", I64)]),
    # forced liquidations (perpetual only)
    "forceOrder": pa.schema(COMMON + [
        ("side", pa.string()), ("order_type", pa.string()), ("time_in_force", pa.string()),
        ("qty", F64), ("price", F64), ("avg_price", F64), ("status", pa.string()),
        ("last_filled_qty", F64), ("cum_filled_qty", F64), ("trade_time", I64)]),
}


# ============================================================================ message -> row

def _levels(levels):
    """[["100.0","2.5"], ...] (text) -> ([100.0, ...], [2.5, ...]) (numbers)."""
    return [float(p) for p, _ in levels], [float(q) for _, q in levels]


def parse(stype: str, d: dict, base: dict) -> tuple[dict, object]:
    """Turn the "data" part of a Binance message into one table row.

    `d` uses Binance's one-letter names (b = bid, a = ask, p = price, q = quantity,
    E = event time, T = transaction time, u = update id, ...).
    `base` holds the common columns, already filled in.

    Returns (row, key). The key identifies the event uniquely, even when it arrives
    on two different connections: it is used to drop the copies.
    """
    if stype == "bookTicker":
        row = base | {
            "ts_exchange": ms_to_us(d.get("E")), "ts_transaction": ms_to_us(d.get("T")),
            "update_id": d["u"], "bid_px": float(d["b"]), "bid_qty": float(d["B"]),
            "ask_px": float(d["a"]), "ask_qty": float(d["A"])}
        return row, d["u"]
    if stype == "aggTrade":
        row = base | {
            "ts_exchange": ms_to_us(d["E"]), "agg_id": d["a"], "first_trade_id": d["f"],
            "last_trade_id": d["l"], "price": float(d["p"]), "qty": float(d["q"]),
            "trade_time": ms_to_us(d["T"]), "is_buyer_maker": bool(d["m"])}
        return row, d["a"]
    if stype == "depth":
        bp, bq = _levels(d["b"])
        ap, aq = _levels(d["a"])
        row = base | {
            "ts_exchange": ms_to_us(d["E"]), "ts_transaction": ms_to_us(d.get("T")),
            "first_update_id": d["U"], "final_update_id": d["u"],
            "prev_final_update_id": d.get("pu"),   # perpetual only
            "bid_px": bp, "bid_qty": bq, "ask_px": ap, "ask_qty": aq}
        return row, (d["U"], d["u"])
    if stype == "markPrice":
        row = base | {
            "ts_exchange": ms_to_us(d["E"]), "mark_px": float(d["p"]),
            "index_px": float(d["i"]), "est_settle_px": float(d["P"]),
            "funding_rate": float(d["r"]), "next_funding_time": ms_to_us(d["T"])}
        return row, d["E"]
    if stype == "forceOrder":
        o = d["o"]
        row = base | {
            "ts_exchange": ms_to_us(d["E"]), "side": o["S"], "order_type": o["o"],
            "time_in_force": o["f"], "qty": float(o["q"]), "price": float(o["p"]),
            "avg_price": float(o["ap"]), "status": o["X"], "last_filled_qty": float(o["l"]),
            "cum_filled_qty": float(o["z"]), "trade_time": ms_to_us(o["T"])}
        # liquidations have no id: use time + side + quantity + price + filled quantity
        return row, (o["T"], o["S"], o["q"], o["p"], o["z"])
    raise ValueError(f"unknown stream type: {stype}")


def stream_type(stream_name: str) -> str:
    """'btcusdt@depth@100ms' -> 'depth', 'btcusdt@markPrice@1s' -> 'markPrice'."""
    return stream_name.split("@")[1]


# ============================================================================ duplicates

class Dedupe:
    """Remembers the keys already stored and says whether an event is new.

    One Dedupe is shared by ALL connections, so an event that arrives on two
    connections (redundant copies, or old + new during a rotation) is stored once.
    """

    def __init__(self):
        self.seen: dict[tuple, set] = defaultdict(set)        # keys already stored, per stream
        self.order: dict[tuple, deque] = defaultdict(deque)   # the same keys, oldest first

    def is_new(self, stream_key: tuple, key) -> bool:
        seen = self.seen[stream_key]
        if key in seen:
            return False                       # a copy of an event we already have
        seen.add(key)
        order = self.order[stream_key]
        order.append(key)
        if len(order) > SEEN_KEEP:             # bounded memory: forget the oldest key
            seen.discard(order.popleft())
        return True


# ============================================================================ writing to disk

class ParquetSink:
    """Collects rows in memory and writes them to Parquet files when asked.

    Rows are stored as COLUMNS (one Python list per column) rather than as a list of
    dicts: turning columns into a table is several times faster, so the program
    pauses less while it writes.
    """

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        # (venue, stream) -> {column name -> list of values}, rows not yet turned into tables
        self.cols: dict[tuple[str, str], dict[str, list]] = {}
        # (venue, stream) -> tables built but not yet on disk (a write failed)
        self.pending: dict[tuple[str, str], list[pa.Table]] = defaultdict(list)
        self.written = defaultdict(int)   # rows really on disk, per (venue, stream)
        self.lost = defaultdict(int)      # rows dropped because the disk kept failing
        self.last_flush_ms = 0.0          # how long the last flush took

    def add(self, venue: str, stype: str, row: dict) -> None:
        """Keep one row in memory. Fast: nothing is written to disk here."""
        cols = self.cols.get((venue, stype))
        if cols is None:
            cols = self.cols[(venue, stype)] = {name: [] for name in SCHEMAS[stype].names}
        for name, values in cols.items():
            values.append(row.get(name))

    async def flush(self) -> None:
        """Write every row collected so far to disk."""
        # Swap: `cols` takes the rows collected so far, self.cols starts empty. Messages
        # that arrive while we write go into the new, empty buffer.
        cols, self.cols = self.cols, {}
        if not cols and not self.pending:
            return
        t0 = time.monotonic()
        try:
            # build tables and write them in a separate thread, so receiving goes on
            await asyncio.to_thread(self._build_and_write, cols)
        finally:
            self.last_flush_ms = (time.monotonic() - t0) * 1000
            self._limit_memory()

    def _build_and_write(self, cols) -> None:
        """Runs in the separate thread. Tables that cannot be written stay in self.pending."""
        for key, c in cols.items():
            schema = SCHEMAS[key[1]]
            try:
                table = pa.Table.from_arrays([pa.array(c[f.name], type=f.type) for f in schema],
                                             schema=schema)
            except Exception:
                # a value of the wrong type (a bug, not a disk problem): keep the other
                # streams going, count these rows as lost
                n = len(next(iter(c.values())))
                self.lost[key] += n
                log.exception("could not build table for %s/%s, %d rows lost", *key, n)
                continue
            self.pending[key].append(table)
        for key in list(self.pending):
            while self.pending[key]:
                self._write_table(key, self.pending[key][0])   # raises if the disk fails
                self.written[key] += self.pending[key].pop(0).num_rows
            del self.pending[key]

    def _write_table(self, key, table: pa.Table) -> None:
        """Write one table: one file per hour of arrival time (usually just one)."""
        venue, stype = key
        # hour number of each row (hours since 1970): integer division of ts_local
        hours = pc.divide(table["ts_local"], US_PER_HOUR)
        distinct = pc.unique(hours).to_pylist()
        for h in distinct:
            # all rows in the same hour (the usual case): no need to filter
            part = table if len(distinct) == 1 else table.filter(pc.equal(hours, h))
            dt = datetime.fromtimestamp(h * 3600, tz=timezone.utc)
            folder = (self.data_dir / f"venue={venue}" / f"stream={stype}"
                      / f"date={dt:%Y-%m-%d}" / f"hour={dt:%H}")
            folder.mkdir(parents=True, exist_ok=True)
            name = f"part-{time.time_ns()}"
            tmp = folder / f".{name}.tmp"               # first a hidden file...
            pq.write_table(part, tmp, compression="zstd")
            os.replace(tmp, folder / f"{name}.parquet")  # ...then an instant rename

    def _limit_memory(self) -> None:
        """If the disk stays broken for long, drop the oldest unwritten tables (and count them)."""
        total = sum(t.num_rows for tables in self.pending.values() for t in tables)
        while total > MAX_PENDING_ROWS:
            key = max(self.pending, key=lambda k: sum(t.num_rows for t in self.pending[k]))
            dropped = self.pending[key].pop(0)
            total -= dropped.num_rows
            self.lost[key] += dropped.num_rows
            log.error("ALERT: dropped %d unwritten rows of %s/%s", dropped.num_rows, *key)


# ============================================================================ CSV log files

class CsvLog:
    """A CSV file that rows are appended to. Each write opens, appends and closes the
    file, so it stays valid even if the program stops suddenly."""

    def __init__(self, path: Path, header: list[str]):
        self.path = path
        if path.exists():
            with path.open(newline="") as f:
                old_header = next(csv.reader(f), None)
            if old_header != header:
                # the columns changed (new program version): keep the old file aside
                # instead of mixing two formats in one file
                path.rename(path.with_name(f"{path.stem}_until_{int(time.time())}{path.suffix}"))
        if not path.exists():
            with path.open("w", newline="") as f:
                csv.writer(f).writerow(header)

    def write(self, *row) -> None:
        with self.path.open("a", newline="") as f:
            csv.writer(f).writerow(row)


# ============================================================================ counters

class Stats:
    """Per-stream counters, read every minute to write health.csv.

    They count ACCEPTED messages (new, kept in memory). How many are really on disk
    is in ParquetSink.written.
    """

    def __init__(self):
        self.minute = defaultdict(int)     # messages in the current minute
        self.total = defaultdict(int)      # messages since start
        self.dupes = defaultdict(int)      # copies dropped since start
        self.last_seen: dict[tuple[str, str], int] = {}   # ts_local of the latest message
        self.max_gap = defaultdict(int)    # longest silence in the current minute (us)

    def hit(self, key, ts):
        self.minute[key] += 1
        self.total[key] += 1
        last = self.last_seen.get(key)
        if last is not None and ts - last > self.max_gap[key]:
            self.max_gap[key] = ts - last
        self.last_seen[key] = ts


def http_get_json(url: str, timeout: float = 10):
    """Plain HTTP GET; returns the JSON of the answer."""
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


# ============================================================================ one Binance connection

class Feed:
    """One WebSocket address carrying one or more streams, kept open forever.

    With `copies: 2` the Collector builds two identical Feeds (e.g. perp_depth#1 and
    perp_depth#2): each has its own connection, and they share the same Dedupe.
    """

    def __init__(self, cfg: dict, app: "Collector", copy: int = 1):
        self.name = cfg["name"] if cfg.get("copies", 1) == 1 else f"{cfg['name']}#{copy}"
        self.venue = cfg["venue"]
        self.symbol = cfg.get("symbol", "BTCUSDT")
        self.streams = cfg["streams"]
        # several streams on one connection: ...?streams=btcusdt@aggTrade/btcusdt@markPrice@1s
        self.url = cfg["url"] + "?streams=" + "/".join(self.streams)
        self.snapshot_url = cfg.get("snapshot_url")
        self.app = app
        self.tasks: set[asyncio.Task] = set()   # connections currently open

    def expected_keys(self):
        """The (venue, stream) pairs this feed should deliver."""
        return [(self.venue, stream_type(s)) for s in self.streams]

    # ---------------------------------------------------------------- one message
    def _handle(self, raw, ts_local: int, conn_id: str) -> str | None:
        """Parse one message and, if it is new, keep it in memory.
        Returns the stream type (None if it was not a data message)."""
        msg = json_loads(raw)                  # text -> Python dict
        if "stream" not in msg:                # service replies, not market data
            return None
        stype = stream_type(msg["stream"])
        base = {"ts_local": ts_local, "ts_exchange": None, "venue": self.venue,
                "symbol": self.symbol, "conn_id": conn_id}
        row, key = parse(stype, msg["data"], base)
        stream_key = (self.venue, stype)
        if not self.app.dedupe.is_new(stream_key, key):
            self.app.stats.dupes[stream_key] += 1    # same event, already received elsewhere
            return stype
        self.app.sink.add(self.venue, stype, row)
        self.app.stats.hit(stream_key, ts_local)
        return stype

    # ---------------------------------------------------------------- life of one connection
    async def _connection(self, conn_id: str, ready: asyncio.Event) -> None:
        """Open the WebSocket and receive messages until the connection ends.

        `ready` is set once every (non-sparse) stream has delivered at least one
        message on THIS connection: only then may a rotation close the old one.
        """
        a = self.app
        opened = now_us()
        n_msgs = 0
        last_msg = opened
        reason = "closed"
        waiting = {stream_type(s) for s in self.streams} - SPARSE_STREAMS
        try:
            # ping every 20 s to say "still here"; if Binance does not answer within 60 s
            # the connection is dead. Messages up to 4 MB.
            async with connect(self.url, ping_interval=20, ping_timeout=60,
                               open_timeout=15, max_size=2**22) as ws:
                a.conn_log.write(utc_iso(now_us()), "open", self.name, conn_id, "")
                log.info("[%s] connected %s", self.name, conn_id)
                while True:
                    # wait for the next message; after `silence_timeout` seconds of
                    # silence the connection is considered dead and reopened
                    raw = await asyncio.wait_for(ws.recv(), timeout=a.silence_timeout)
                    ts_local = now_us()        # FIRST thing: the exact arrival time
                    stype = self._handle(raw, ts_local, conn_id)
                    n_msgs += 1
                    last_msg = ts_local
                    if waiting and stype in waiting:
                        waiting.discard(stype)
                        if stype == "depth" and self.snapshot_url:
                            # book changes are now flowing: take a full picture to start from
                            asyncio.create_task(self.snapshot(conn_id))
                        if not waiting:
                            ready.set()
        except asyncio.CancelledError:
            reason = "closed by us (rotation or shutdown)"
            raise
        except asyncio.TimeoutError:
            reason = f"silent > {a.silence_timeout}s"
        except Exception as e:                  # network, closed by Binance, bad message
            reason = f"{type(e).__name__}: {e}"[:300]
        finally:
            t = now_us()
            # reason, duration, messages received, and how long it had been silent when it
            # ended (a long silence means it stalled before dropping)
            detail = (f"{reason} | lasted {(t - opened) / 1e6:.0f}s | {n_msgs} msgs"
                      f" | silent for {(t - last_msg) / 1e6:.1f}s")
            a.conn_log.write(utc_iso(t), "close", self.name, conn_id, detail)
            log.warning("[%s] connection %s ended: %s", self.name, conn_id, detail)

    def _start(self):
        """Start a new connection in the background. Returns (task, 'ready' flag)."""
        conn_id = uuid.uuid4().hex[:8]
        ready = asyncio.Event()
        task = asyncio.create_task(self._connection(conn_id, ready))
        self.tasks.add(task)                    # remembered until it ends
        task.add_done_callback(self.tasks.discard)
        return task, ready

    # ---------------------------------------------------------------- keep the feed alive
    async def run(self) -> None:
        """Keep this feed connected until the program stops."""
        try:
            await self._keep_alive()
        finally:
            # on shutdown, close our connections too (they are separate tasks)
            for t in list(self.tasks):
                t.cancel()
            await asyncio.gather(*self.tasks, return_exceptions=True)

    async def _keep_alive(self) -> None:
        """Reopen the connection when it drops; rotate it before Binance's 24 h limit."""
        backoff = 1.0                           # wait before reconnecting (seconds)
        task, _ = self._start()
        started = time.monotonic()
        wait = self.app.rotate_seconds          # time until the next rotation attempt
        while True:
            # sleep until the connection dies OR `wait` runs out
            done, _ = await asyncio.wait({task}, timeout=wait)

            if task in done:
                # CASE A: the connection dropped. Reopen after 1, 2, 4... up to 60 s,
                # so we do not hammer Binance if the problem lasts.
                if time.monotonic() - started > 60:
                    backoff = 1.0               # it had been up for a while: start from 1 s
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)
                task, _ = self._start()
                started, wait = time.monotonic(), self.app.rotate_seconds
                continue

            # CASE B: 23 hours have passed. Open the new connection BEFORE closing the old.
            new_task, ready = self._start()
            try:
                await asyncio.wait_for(ready.wait(), timeout=30)
            except asyncio.TimeoutError:
                # the new one does not receive every stream: close it and keep the old
                # one, which still has about an hour before the limit. Retry in 2 minutes.
                log.warning("[%s] new connection not receiving every stream after 30s: "
                            "keeping the old one, retry in 120s", self.name)
                new_task.cancel()
                wait = 120
                continue
            # both open for a few seconds: late messages of the old connection still
            # arrive and are stored; the copies are dropped by Dedupe
            await asyncio.sleep(self.app.rotate_overlap)
            task.cancel()
            task, started, wait = new_task, time.monotonic(), self.app.rotate_seconds

    # ---------------------------------------------------------------- book snapshot
    async def snapshot(self, conn_id: str) -> None:
        """Download the full book over REST and store it as a depth_snapshot row."""
        try:
            t0 = now_us()                                      # when we asked
            snap = await asyncio.to_thread(http_get_json, self.snapshot_url)
            t1 = now_us()                                      # when it arrived
            bp, bq = _levels(snap["bids"])
            ap, aq = _levels(snap["asks"])
            row = {"ts_local": t1, "ts_exchange": ms_to_us(snap.get("E")), "venue": self.venue,
                   "symbol": self.symbol, "conn_id": conn_id, "ts_request": t0,
                   "last_update_id": snap["lastUpdateId"],
                   "bid_px": bp, "bid_qty": bq, "ask_px": ap, "ask_qty": aq}
            self.app.sink.add(self.venue, "depth_snapshot", row)
        except Exception as e:
            log.error("[%s] snapshot failed: %s", self.name, e)


# ============================================================================ the whole program

class Collector:
    def __init__(self, cfg: dict):
        # ---- settings from config.yaml (with defaults)
        self.data_dir = Path(cfg["data_dir"])
        self.log_dir = Path(cfg["log_dir"])
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.flush_seconds = cfg.get("flush_seconds", 60)
        self.rotate_seconds = cfg.get("rotate_hours", 23) * 3600
        self.rotate_overlap = cfg.get("rotate_overlap_s", 5)
        self.silence_timeout = cfg.get("silence_timeout_s", 30)
        self.snapshot_every = cfg.get("snapshot_every_s", 600)
        self.clock_url = cfg.get("clock_url")
        # ---- shared parts
        self.sink = ParquetSink(self.data_dir)
        self.stats = Stats()
        self.dedupe = Dedupe()
        # ---- log files
        self.conn_log = CsvLog(self.log_dir / "connections.csv",
                               ["ts_utc", "event", "feed", "conn_id", "detail"])
        self.health_log = CsvLog(self.log_dir / "health.csv",
                                 ["ts_utc", "venue", "stream", "msgs_last_min", "total", "dupes",
                                  "secs_since_last", "max_gap_s", "written", "lost"])
        self.clock_log = CsvLog(self.log_dir / "clock.csv",
                                ["ts_utc", "local_before_us", "server_us", "local_after_us",
                                 "offset_us", "rtt_us"])
        self.loop_log = CsvLog(self.log_dir / "loop.csv",
                               ["ts_utc", "max_loop_lag_ms", "last_flush_ms"])
        # ---- one Feed per connection (two when the feed has copies: 2)
        self.feeds = [Feed(f, self, copy=i + 1)
                      for f in cfg["feeds"] for i in range(f.get("copies", 1))]
        self.max_loop_lag = 0.0

    # ---------------------------------------------------------------- periodic jobs
    async def flusher(self):
        """Every `flush_seconds`: write to disk."""
        while True:
            await asyncio.sleep(self.flush_seconds)
            try:
                await self.sink.flush()
            except Exception:
                log.exception("write to disk failed (rows stay in memory, retry next time)")

    async def health(self):
        """Every minute: one row per stream in health.csv, alerts in the log."""
        while True:
            await asyncio.sleep(60)
            t = now_us()
            # each (venue, stream) once, even if two connections deliver it
            keys = sorted({k for feed in self.feeds for k in feed.expected_keys()})
            for key in keys:
                n = self.stats.minute.pop(key, 0)
                last = self.stats.last_seen.get(key)
                since = (t - last) / 1e6 if last else -1
                # longest silence of the minute, including the one still running now:
                # so a 40 s hole that ended between two checks is not missed
                gap = max(self.stats.max_gap.pop(key, 0) / 1e6, since)
                self.health_log.write(utc_iso(t), *key, n, self.stats.total[key],
                                      self.stats.dupes[key], f"{since:.1f}", f"{gap:.1f}",
                                      self.sink.written[key], self.sink.lost[key])
                if key[1] not in SPARSE_STREAMS and (last is None or gap > self.silence_timeout):
                    log.error("ALERT: %s/%s silent for %ss this minute",
                              *key, "ever" if last is None else f"{gap:.0f}")
            free = shutil.disk_usage(self.data_dir).free
            if free < MIN_FREE_BYTES:
                log.error("ALERT: only %.1f GB free on disk", free / 1024**3)
            # internal delay of the program over the last minute
            self.loop_log.write(utc_iso(t), f"{self.max_loop_lag:.1f}",
                                f"{self.sink.last_flush_ms:.0f}")
            self.max_loop_lag = 0.0

    async def loop_lag(self):
        """Measure whether the program itself is running late.

        Ask to sleep 100 ms and measure how long the sleep really lasted. If it lasted
        much longer, the program was busy and incoming messages were waiting. If this
        stays small while messages arrive late, the delay is in the network, not here.
        """
        while True:
            t0 = time.monotonic()
            await asyncio.sleep(0.1)
            lag_ms = (time.monotonic() - t0 - 0.1) * 1000
            self.max_loop_lag = max(self.max_loop_lag, lag_ms)

    async def periodic_snapshots(self):
        """Every `snapshot_every` seconds: one book snapshot per market."""
        while True:
            await asyncio.sleep(self.snapshot_every)
            done = set()
            for f in self.feeds:
                if f.snapshot_url and f.snapshot_url not in done:
                    done.add(f.snapshot_url)
                    await f.snapshot("periodic")

    async def clock(self):
        """Every minute: offset between our clock and Binance's.

        offset = Binance time - midpoint between sending and receiving.
        rtt = round-trip time: the smaller it is, the more precise the offset.
        """
        if not self.clock_url:
            return
        while True:
            try:
                t0 = now_us()
                srv = await asyncio.to_thread(http_get_json, self.clock_url)
                t1 = now_us()
                server_us = srv["serverTime"] * 1000
                self.clock_log.write(utc_iso(t1), t0, server_us, t1,
                                     server_us - (t0 + t1) // 2, t1 - t0)
            except Exception as e:
                log.warning("clock check failed: %s", e)
            await asyncio.sleep(60)

    # ---------------------------------------------------------------- start and stop
    async def run(self):
        stop = asyncio.Event()                  # when set, the program stops
        loop = asyncio.get_running_loop()
        for s in (signal.SIGINT, signal.SIGTERM):   # Ctrl+C, or systemd saying "stop"
            loop.add_signal_handler(s, stop.set)
        jobs = [f.run() for f in self.feeds] + [
            self.flusher(), self.health(), self.loop_lag(), self.periodic_snapshots(), self.clock()]
        tasks = [asyncio.create_task(j) for j in jobs]   # all run side by side
        log.info("collector started: %d connections, data in %s",
                 len(self.feeds), self.data_dir.resolve())
        await stop.wait()
        log.info("stopping: final write to disk")
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.sink.flush()                 # nothing is left in memory


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    log.info("JSON parser: %s", "orjson" if json_loads is not json.loads else "json (standard)")
    # uvloop is a faster replacement for asyncio's event loop (the part that juggles the
    # connections). Small gain; optional: without it, standard asyncio is used.
    try:
        import uvloop
        run = uvloop.run
    except ImportError:
        run = asyncio.run
    log.info("event loop: %s", "uvloop" if run is not asyncio.run else "asyncio (standard)")
    run(Collector(cfg).run())


if __name__ == "__main__":
    main()
