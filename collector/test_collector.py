"""Tests for collector.py. No network: Binance is replaced by a fake WebSocket.

Run from this folder:   python -m pytest -q test_collector.py
"""
import asyncio
import json
import os
import sys
from pathlib import Path

import pyarrow.dataset as ds
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import collector as c  # noqa: E402


# ---------------------------------------------------------------- helpers
def make_app(tmp_path, feeds=None, **extra):
    cfg = {"data_dir": str(tmp_path / "data"), "log_dir": str(tmp_path / "logs"),
           "feeds": feeds or [{"name": "perp_depth", "venue": "binance_um", "url": "wss://x",
                               "streams": ["btcusdt@depth@100ms"]}]}
    cfg.update(extra)
    return c.Collector(cfg)


def depth_msg(U, u, pu=None):
    return json.dumps({"stream": "btcusdt@depth@100ms", "data": {
        "E": 1796058492387, "T": 1796058492385, "U": U, "u": u, "pu": pu,
        "b": [["100", "2"]], "a": []}})


def book_msg(u):
    return json.dumps({"stream": "btcusdt@bookTicker", "data": {
        "u": u, "b": "100", "B": "1", "a": "101", "A": "2", "E": 1796058492387, "T": 1796058492385}})


def rows_on_disk(app, stream):
    path = app.data_dir / "venue=binance_um" / f"stream={stream}"
    if not path.exists():
        return []
    t = ds.dataset(path, format="parquet", partitioning="hive").to_table()
    return t.to_pylist()


# ---------------------------------------------------------------- duplicates
def test_late_event_from_old_connection_is_kept(tmp_path):
    """Review finding 1: 1, then 5 (new conn), then 2-4 late (old conn) -> all kept."""
    app = make_app(tmp_path)
    feed = app.feeds[0]
    feed._handle(depth_msg(1, 1, 0), c.now_us(), "old")
    feed._handle(depth_msg(5, 5, 4), c.now_us(), "new")
    feed._handle(depth_msg(2, 4, 1), c.now_us(), "old")
    asyncio.run(app.sink.flush())
    assert sorted(r["final_update_id"] for r in rows_on_disk(app, "depth")) == [1, 4, 5]


def test_copy_of_same_event_is_dropped(tmp_path):
    app = make_app(tmp_path)
    feed = app.feeds[0]
    feed._handle(depth_msg(5, 5, 4), c.now_us(), "a")
    feed._handle(depth_msg(5, 5, 4), c.now_us(), "b")
    asyncio.run(app.sink.flush())
    assert len(rows_on_disk(app, "depth")) == 1
    assert app.stats.dupes[("binance_um", "depth")] == 1


def test_dedupe_memory_is_bounded(monkeypatch):
    monkeypatch.setattr(c, "SEEN_KEEP", 3)
    d = c.Dedupe()
    for k in range(10):
        assert d.is_new(("v", "s"), k)
    assert len(d.seen[("v", "s")]) == 3


def test_copies_share_one_dedupe(tmp_path):
    feeds = [{"name": "perp_book", "venue": "binance_um", "url": "wss://x",
              "streams": ["btcusdt@bookTicker"], "copies": 2}]
    app = make_app(tmp_path, feeds=feeds)
    assert [f.name for f in app.feeds] == ["perp_book#1", "perp_book#2"]
    app.feeds[0]._handle(book_msg(7), c.now_us(), "a")
    app.feeds[1]._handle(book_msg(7), c.now_us(), "b")
    assert app.stats.total[("binance_um", "bookTicker")] == 1


# ---------------------------------------------------------------- writing to disk
def test_failed_write_keeps_rows_and_retries(tmp_path):
    """Review finding 4: a failed write must not lose the rows."""
    app = make_app(tmp_path)
    feed = app.feeds[0]
    for i in range(1, 4):
        feed._handle(depth_msg(i, i, i - 1), c.now_us(), "a")
    real_write = app.sink._write_table

    def broken(*a, **k):
        raise OSError("disk full")
    app.sink._write_table = broken
    with pytest.raises(OSError):
        asyncio.run(app.sink.flush())
    assert app.sink.written[("binance_um", "depth")] == 0
    assert sum(t.num_rows for t in app.sink.pending[("binance_um", "depth")]) == 3

    app.sink._write_table = real_write          # the disk works again
    feed._handle(depth_msg(4, 4, 3), c.now_us(), "a")
    asyncio.run(app.sink.flush())
    assert sorted(r["final_update_id"] for r in rows_on_disk(app, "depth")) == [1, 2, 3, 4]
    assert app.sink.written[("binance_um", "depth")] == 4
    assert app.sink.lost[("binance_um", "depth")] == 0


def test_rows_are_split_by_hour(tmp_path):
    app = make_app(tmp_path)
    feed = app.feeds[0]
    hour = c.US_PER_HOUR
    feed._handle(depth_msg(1, 1, 0), 499_000 * hour + 5, "a")      # one hour
    feed._handle(depth_msg(2, 2, 1), 499_001 * hour + 5, "a")      # the next hour
    asyncio.run(app.sink.flush())
    hours = sorted({r["hour"] for r in rows_on_disk(app, "depth")})
    assert len(hours) == 2


def test_no_temporary_files_left(tmp_path):
    app = make_app(tmp_path)
    app.feeds[0]._handle(depth_msg(1, 1, 0), c.now_us(), "a")
    asyncio.run(app.sink.flush())
    assert not [p for p in app.data_dir.rglob("*") if p.name.endswith(".tmp")]


# ---------------------------------------------------------------- logs and counters
def test_csv_log_with_new_columns_starts_new_file(tmp_path):
    p = tmp_path / "health.csv"
    p.write_text("ts_utc,old_column\n1,2\n")
    c.CsvLog(p, ["ts_utc", "new_column"])
    assert p.read_text().splitlines() == ["ts_utc,new_column"]
    assert len(list(tmp_path.glob("health_until_*.csv"))) == 1


def test_longest_silence_of_the_minute_is_kept():
    """Review finding 5: a 40 s hole between two health checks must be seen."""
    s = c.Stats()
    key = ("binance_um", "depth")
    s.hit(key, 0)
    s.hit(key, 40_000_000)       # 40 s later
    s.hit(key, 40_100_000)
    assert s.max_gap[key] == 40_000_000


# ---------------------------------------------------------------- rotation (fake Binance)
class FakeWS:
    """Plays the role of a WebSocket: hands out messages from a script."""

    def __init__(self, script):
        self.script = list(script)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def recv(self):
        if self.script:
            await asyncio.sleep(0.01)
            return self.script.pop(0)
        await asyncio.sleep(3600)   # then silence


def run_rotation(tmp_path, monkeypatch, scripts, seconds):
    """Run one feed with rotation every 0.2 s; each new connection gets the next script."""
    feeds = [{"name": "perp", "venue": "binance_um", "url": "wss://x",
              "streams": ["btcusdt@bookTicker", "btcusdt@depth@100ms"]}]
    app = make_app(tmp_path, feeds=feeds, rotate_overlap_s=0.05, silence_timeout_s=100)
    app.rotate_seconds = 0.2
    opened = []

    def fake_connect(url, **kw):
        opened.append(url)
        return FakeWS(scripts[len(opened) - 1] if len(opened) <= len(scripts) else [])
    monkeypatch.setattr(c, "connect", fake_connect)

    async def go():
        task = asyncio.create_task(app.feeds[0].run())
        await asyncio.sleep(seconds)
        # read the log BEFORE stopping: stopping closes every connection anyway
        before_stop = (tmp_path / "logs" / "connections.csv").read_text()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return before_stop
    return app, asyncio.run(go())


def test_rotation_waits_for_every_stream(tmp_path, monkeypatch):
    """Review finding 2: a new connection that only delivers bookTicker is not 'ready';
    the old connection must stay open."""
    monkeypatch.setattr(asyncio, "wait_for", _fast_wait_for(asyncio.wait_for))
    old = [book_msg(1), depth_msg(1, 1, 0)]
    new_without_depth = [book_msg(2)]
    app, conn_log = run_rotation(tmp_path, monkeypatch, [old, new_without_depth], 0.6)
    assert "closed by us" in conn_log           # the NEW one was closed...
    first_conn = conn_log.splitlines()[1].split(",")[3]
    closed = [l for l in conn_log.splitlines() if ",close," in l]
    assert all(first_conn not in l for l in closed)   # ...never the old one


def test_rotation_with_full_new_connection_closes_old(tmp_path, monkeypatch):
    old = [book_msg(1), depth_msg(1, 1, 0)]
    new = [book_msg(2), depth_msg(2, 2, 1)]
    app, conn_log = run_rotation(tmp_path, monkeypatch, [old, new], 0.5)
    first_conn = conn_log.splitlines()[1].split(",")[3]
    closed = [l for l in conn_log.splitlines() if ",close," in l and first_conn in l]
    assert closed and "rotation" in closed[0]


def _fast_wait_for(real):
    """Make the 30 s 'ready' timeout of a rotation last 0.1 s in tests."""
    async def wait_for(aw, timeout):
        return await real(aw, timeout=0.1 if timeout == 30 else timeout)
    return wait_for
