"""Fast reading of the collector's Parquet data.

The data folder looks like:
    data/venue=binance_um/stream=depth/date=2026-11-30/hour=13/compact.parquet
                                                              /part-<ns>.parquet

Reading everything into pandas is slow and needs a lot of memory. These functions
read ONLY what is asked for:
  - only the folders of the requested days (the date is in the folder name, so other
    days are never opened),
  - only the requested columns (Parquet stores each column separately),
  - only the rows in the requested time range (compacted files are sorted by
    ts_local, so whole blocks outside the range are skipped without reading them).

Times are integer microseconds since 1970 UTC, like in the data (`ts_local`).
Use `to_us("2026-11-30 13:00")` to build them from text.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

# The folder names (venue=..., stream=..., date=..., hour=...) become columns.
# Declared as text so "05" stays "05" and dates are compared as text (YYYY-MM-DD
# sorts the same way as the dates themselves).
PARTITIONING = ds.partitioning(
    pa.schema([("venue", pa.string()), ("stream", pa.string()),
               ("date", pa.string()), ("hour", pa.string())]),
    flavor="hive")


def to_us(when: str | datetime) -> int:
    """'2026-11-30 13:00' (UTC) or a datetime -> microseconds since 1970."""
    if isinstance(when, str):
        when = datetime.fromisoformat(when)
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return int(when.timestamp() * 1_000_000)


def _days(start_us: int, end_us: int) -> list[str]:
    """Every date 'YYYY-MM-DD' between two times (both included)."""
    d = datetime.fromtimestamp(start_us / 1e6, tz=timezone.utc).date()
    last = datetime.fromtimestamp(end_us / 1e6, tz=timezone.utc).date()
    out = []
    while d <= last:
        out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def load(data_dir: str | Path, venue: str, stream: str,
         start: str | datetime | int | None = None, end: str | datetime | int | None = None,
         columns: list[str] | None = None, dedupe: bool = True) -> pa.Table:
    """Read one stream, optionally only a time range and some columns.

    Parameters
        data_dir  the collector's data folder
        venue     "binance_spot" or "binance_um"
        stream    "bookTicker", "aggTrade", "depth", "depth_snapshot", "markPrice", "forceOrder"
        start/end time range on ts_local: start included, end excluded. Text in UTC,
                  a datetime, or microseconds.
        columns   columns to read (default: all). ts_local is always included, and so
                  are the event-id columns when dedupe is on.
        dedupe    drop repeated copies of the same event (default True)

    Returns a pyarrow Table sorted by ts_local. Use `.to_pandas()` or
    `polars.from_arrow(table)` to continue in pandas or polars.

    Example
        t = load("data", "binance_um", "bookTicker", "2026-11-30 13:00", "2026-11-30 14:00",
                 columns=["bid_px", "ask_px"])
    """
    folder = Path(data_dir) / f"venue={venue}" / f"stream={stream}"
    if not folder.exists():
        raise FileNotFoundError(f"no data for {venue}/{stream} in {data_dir}")
    # Sync writes visible *.parquet.<id>.part files before atomically publishing them.
    # Passing only published files also avoids probing a temporary file locked on Windows.
    start_us = None if start is None else (start if isinstance(start, int) else to_us(start))
    end_us = None if end is None else (end if isinstance(end, int) else to_us(end))
    # Only list the folders of the requested days: listing every day of a long archive,
    # once per call, was a visible share of the run time (pathlib glob, 2026-12-16 profile).
    if start_us is not None and end_us is not None:
        paths = [p for d in _days(start_us, end_us - 1) for p in folder.glob(f"date={d}/hour=*/*.parquet")]
    else:
        paths = list(folder.glob("date=*/hour=*/*.parquet"))
    paths = [p for p in paths if not p.name.startswith((".", "_"))]
    files = [str(p) for p in paths]
    if not files:
        files = [str(p) for p in folder.glob("date=*/hour=*/*.parquet")][:1]   # keeps the schema
    dataset = ds.dataset(files, format="parquet", partitioning=PARTITIONING,
                         partition_base_dir=str(folder))

    # row filter: the time range on ts_local ...
    flt = None
    if start_us is not None:
        flt = ds.field("ts_local") >= start_us
    if end_us is not None:
        cond = ds.field("ts_local") < end_us
        flt = cond if flt is None else flt & cond
    # ... plus the days, which lets pyarrow skip the other days' folders entirely
    if start_us is not None and end_us is not None:
        flt = flt & ds.field("date").isin(_days(start_us, end_us - 1))

    keys = EVENT_KEY.get(stream, []) if dedupe else []
    # Compaction already keeps one copy of every event: when only compacted files are read,
    # the (costly) de-duplication has nothing to do.
    if paths and all(p.name == "compact.parquet" for p in paths):
        keys = []
    if columns is not None:
        columns = ["ts_local"] + [c for c in columns + keys if c != "ts_local"]
        columns = list(dict.fromkeys(columns))      # no column twice
    table = dataset.to_table(columns=columns, filter=flt)
    # several files per hour are read in no particular order: sort by arrival time
    table = table.sort_by("ts_local")
    if keys:
        table = _drop_duplicates(table, keys)
    return table


# Columns that identify one event, per stream (same as the collector and compact.py).
# Duplicates exist only where two collectors ran side by side (e.g. during an update)
# and the hour is not compacted yet; compaction removes them for good.
EVENT_KEY = {
    "bookTicker": ["update_id"],
    "aggTrade": ["agg_id"],
    "depth": ["first_update_id", "final_update_id"],
    "markPrice": ["ts_exchange"],
    "forceOrder": ["trade_time", "side", "qty", "price", "cum_filled_qty"],
}


def _drop_duplicates(table: pa.Table, keys: list[str]) -> pa.Table:
    """Keep the first-arrived copy of every event (table sorted by ts_local)."""
    if table.num_rows == 0:
        return table
    indexed = table.select(keys).append_column("_row", pa.array(range(table.num_rows), pa.int64()))
    # row number of the first copy of each event, back in arrival order
    first = indexed.group_by(keys, use_threads=False).aggregate([("_row", "min")])["_row_min"]
    first = pc.take(first, pc.sort_indices(first))
    return table.take(first)


def duckdb_query(data_dir: str | Path, sql: str):
    """Run SQL with DuckDB over all the data (needs `pip install duckdb`).

    In the SQL, the table `data` contains every stream; the folder names are columns.
    Example
        duckdb_query("data", '''
            SELECT stream, count(*) AS rows
            FROM data WHERE venue = 'binance_um' AND date = '2026-11-30'
            GROUP BY stream''')
    Different streams have different columns: select the columns of one stream at a time.
    """
    import duckdb  # imported here so the rest of this module works without duckdb
    pattern = str(Path(data_dir) / "venue=*/stream=*/date=*/hour=*/*.parquet")
    con = duckdb.connect()
    con.execute(f"CREATE VIEW data AS SELECT * FROM read_parquet('{pattern}', "
                "hive_partitioning = true, union_by_name = true)")
    return con.execute(sql).arrow()
