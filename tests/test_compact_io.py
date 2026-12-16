"""Tests for collector/compact.py and src/raven/io.py (no network, temporary folders).

Run from the repository root:   python -m pytest -q tests
"""
import itertools
import os
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "collector"))
sys.path.insert(0, str(ROOT / "src"))
import compact  # noqa: E402
from raven import io  # noqa: E402

HOUR_US = 3_600_000_000
_PART_NO = itertools.count()               # Windows clocks can repeat time_ns() between calls
T0 = io.to_us("2026-11-30 13:00")          # start of a test hour


def write_part(folder: Path, ts_values, ids=None):
    """A fake bookTicker part file with the given ts_local values (and update ids)."""
    folder.mkdir(parents=True, exist_ok=True)
    ids = ids if ids is not None else [ts - T0 for ts in ts_values]   # distinct by default
    t = pa.table({"ts_local": pa.array(ts_values, pa.int64()),
                  "update_id": pa.array(ids, pa.int64()),
                  "bid_px": pa.array([100.0 + i for i in range(len(ts_values))])})
    path = folder / f"part-{time.time_ns()}-{next(_PART_NO):06d}.parquet"
    pq.write_table(t, path)
    return path


def hour_folder(root: Path, stream="bookTicker", date="2026-11-30", hour="13"):
    return root / "venue=binance_um" / f"stream={stream}" / f"date={date}" / f"hour={hour}"


# ---------------------------------------------------------------- compaction
def test_compaction_merges_and_sorts(tmp_path):
    f = hour_folder(tmp_path)
    write_part(f, [T0 + 30, T0 + 10])
    write_part(f, [T0 + 20])
    compact.compact_folder(f)
    files = list(f.glob("*.parquet"))
    assert [p.name for p in files] == ["compact.parquet"]
    assert pq.read_table(files[0])["ts_local"].to_pylist() == [T0 + 10, T0 + 20, T0 + 30]


def test_late_part_is_merged_on_next_run(tmp_path):
    f = hour_folder(tmp_path)
    write_part(f, [T0 + 1])
    compact.compact_folder(f)
    write_part(f, [T0 + 2])                 # written after the first compaction
    compact.compact_folder(f)
    assert pq.read_table(f / "compact.parquet")["ts_local"].to_pylist() == [T0 + 1, T0 + 2]


def test_interrupted_run_does_not_duplicate(tmp_path):
    """Killed after the rename but before deleting the parts: next run must not merge them again."""
    f = hour_folder(tmp_path)
    p = write_part(f, [T0 + 1, T0 + 2])
    compact.compact_folder(f)
    # simulate the leftover: put the part back as if it had not been deleted
    pq.write_table(pq.read_table(f / "compact.parquet").replace_schema_metadata(None), p)
    compact.compact_folder(f)
    assert not list(f.glob("part-*.parquet"))
    assert pq.read_table(f / "compact.parquet").num_rows == 2


def test_recent_hours_are_not_touched(tmp_path, monkeypatch):
    now = compact.datetime.now(compact.timezone.utc)
    f = hour_folder(tmp_path, date=now.strftime("%Y-%m-%d"), hour=now.strftime("%H"))
    write_part(f, [io.to_us(now)])
    monkeypatch.setattr(sys, "argv", ["compact.py", str(tmp_path)])
    compact.main()
    assert list(f.glob("part-*.parquet"))   # current hour left alone
    assert not (f / "compact.parquet").exists()


def test_compaction_drops_copies_from_two_collectors(tmp_path):
    """Old and new collector side by side: the same update arrives twice; keep the first."""
    f = hour_folder(tmp_path)
    write_part(f, [T0 + 10, T0 + 20], ids=[1, 2])      # old collector
    write_part(f, [T0 + 12, T0 + 15], ids=[1, 2])      # new collector, update 2 arrived first
    compact.compact_folder(f)
    t = pq.read_table(f / "compact.parquet")
    assert t["update_id"].to_pylist() == [1, 2]
    assert t["ts_local"].to_pylist() == [T0 + 10, T0 + 15]


def test_busy_hour_is_merged_in_pieces(tmp_path):
    """One piece per minute when parts do not overlap, and the result is still sorted."""
    f = hour_folder(tmp_path)
    for m in range(5):
        write_part(f, [T0 + m * 60_000_000 + k for k in range(3)])
    msg = compact.compact_folder(f)
    assert "largest piece 3 rows" in msg
    ts = pq.read_table(f / "compact.parquet")["ts_local"].to_pylist()
    assert ts == sorted(ts) and len(ts) == 15


def test_overlapping_parts_are_merged_together(tmp_path):
    f = hour_folder(tmp_path)
    write_part(f, [T0 + 10, T0 + 40])
    write_part(f, [T0 + 50])
    write_part(f, [T0 + 20, T0 + 30])       # late part, inside the first part's range
    msg = compact.compact_folder(f)
    assert "largest piece 4 rows" in msg     # parts 1 and 3 merged; part 2 alone
    assert pq.read_table(f / "compact.parquet")["ts_local"].to_pylist() == [T0 + 10, T0 + 20, T0 + 30,
                                                                         T0 + 40, T0 + 50]


def test_copy_across_piece_boundary_is_dropped(tmp_path):
    """The same event on both sides of a piece boundary: keep the earlier copy."""
    f = hour_folder(tmp_path)
    write_part(f, [T0 + 10, T0 + 20], ids=[1, 2])
    write_part(f, [T0 + 21, T0 + 30], ids=[2, 3])
    compact.compact_folder(f)
    t = pq.read_table(f / "compact.parquet")
    assert t["update_id"].to_pylist() == [1, 2, 3]
    assert t["ts_local"].to_pylist() == [T0 + 10, T0 + 20, T0 + 30]


def test_late_part_inside_compacted_range(tmp_path):
    f = hour_folder(tmp_path)
    write_part(f, [T0 + 10, T0 + 30])
    compact.compact_folder(f)
    write_part(f, [T0 + 20])
    compact.compact_folder(f)
    t = pq.read_table(f / "compact.parquet")
    assert t["ts_local"].to_pylist() == [T0 + 10, T0 + 20, T0 + 30]
    assert len(compact.parts_already_merged(f / "compact.parquet")) == 2


def test_empty_part_and_all_null_column(tmp_path):
    """Venue feeds can write an empty minute, or a minute where a column is all null."""
    f = hour_folder(tmp_path, stream="bbo")
    f.mkdir(parents=True)
    pq.write_table(pa.table({"ts_local": pa.array([], pa.int64()), "x": pa.array([], pa.float64())}),
                   f / "part-1.parquet")
    pq.write_table(pa.table({"ts_local": pa.array([T0 + 2], pa.int64()), "x": pa.array([None])}),
                   f / "part-2.parquet")
    pq.write_table(pa.table({"ts_local": pa.array([T0 + 1], pa.int64()), "x": pa.array([1.5])}),
                   f / "part-3.parquet")
    compact.compact_folder(f)
    t = pq.read_table(f / "compact.parquet")
    assert t["ts_local"].to_pylist() == [T0 + 1, T0 + 2]
    assert t["x"].to_pylist() == [1.5, None]
    assert not list(f.glob("part-*.parquet"))


def test_failed_merge_leaves_parts_untouched(tmp_path, monkeypatch):
    f = hour_folder(tmp_path)
    write_part(f, [T0 + 1])
    monkeypatch.setattr(compact, "drop_duplicates", lambda *a: (_ for _ in ()).throw(MemoryError()))
    try:
        compact.compact_folder(f)
    except MemoryError:
        pass
    assert len(list(f.glob("part-*.parquet"))) == 1
    assert not (f / "compact.parquet").exists() and not list(f.glob(".compact-*"))


# ---------------------------------------------------------------- reading
def test_load_drops_copies_before_compaction(tmp_path):
    f = hour_folder(tmp_path)
    write_part(f, [T0 + 10], ids=[1])
    write_part(f, [T0 + 12], ids=[1])
    assert io.load(tmp_path, "binance_um", "bookTicker")["ts_local"].to_pylist() == [T0 + 10]
    assert io.load(tmp_path, "binance_um", "bookTicker", dedupe=False).num_rows == 2


def test_load_filters_time_and_columns(tmp_path):
    write_part(hour_folder(tmp_path, hour="13"), [T0 + 5, T0 + 1])
    write_part(hour_folder(tmp_path, hour="14"), [T0 + HOUR_US + 5])
    write_part(hour_folder(tmp_path, date="2026-12-01", hour="00"), [T0 + 11 * HOUR_US])
    t = io.load(tmp_path, "binance_um", "bookTicker",
                "2026-11-30 13:00", "2026-11-30 14:00", columns=["bid_px"])
    assert t.column_names == ["ts_local", "bid_px", "update_id"]   # id kept for dedupe
    assert t["ts_local"].to_pylist() == [T0 + 1, T0 + 5]     # sorted, hour 14 excluded


def test_load_reads_compacted_and_new_parts_together(tmp_path):
    f = hour_folder(tmp_path)
    write_part(f, [T0 + 1])
    compact.compact_folder(f)
    write_part(f, [T0 + 2])
    t = io.load(tmp_path, "binance_um", "bookTicker")
    assert t["ts_local"].to_pylist() == [T0 + 1, T0 + 2]


def test_load_ignores_temporary_files(tmp_path):
    f = hour_folder(tmp_path)
    write_part(f, [T0 + 1])
    (f / ".compact-123.tmp").write_bytes(b"half written")
    (f / "compact.parquet.transfer.part").write_bytes(b"transfer in progress")
    assert io.load(tmp_path, "binance_um", "bookTicker").num_rows == 1
