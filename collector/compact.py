"""Hourly compaction: merge the many small part-*.parquet files of a finished hour into
one file sorted by ts_local.

WHY
    The collector writes one small file per stream every minute (60 files per hour per
    stream). Reading thousands of small files is slow. One sorted file per hour reads
    much faster, and sorting by ts_local lets readers skip whole blocks when they ask
    for a time range.

SAFETY
    - Runs as a separate program (systemd timer, once an hour): the collector keeps
      running and is never stopped.
    - Only touches hours that ended at least `--min-age-hours` ago (default 2), so it
      never competes with the collector, which may still be writing the last rows of
      the previous hour.
    - The merged file appears with an atomic rename. It records in its own metadata
      the names of the parts it contains. Parts are deleted only after that, so if the
      program is killed half-way, the next run deletes the leftover parts instead of
      merging them twice (no duplicates).
    - Late parts (written after a compaction, e.g. after a disk error) are merged into
      the existing compact file on the next run.

MEMORY
    A busy hour can hold ~10 million rows; merging it in one go used ~2.5 GB and was
    killed by the kernel (3 Dec 2026). So the hour is merged in pieces: every input
    (each part file, and each row group of an existing compact file) is a time range,
    inputs whose ranges overlap are merged together, and the merged pieces are written
    one after another. Parts are written once a minute in arrival order, so a piece is
    usually one minute of data. Out-of-order rows are still handled (their ranges
    overlap, so they land in the same piece); they only cost more memory.

USAGE
    python compact.py data                  # compact every finished hour
    python compact.py data --dry-run        # only print what would be done
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

COMPACT_NAME = "compact.parquet"       # the merged file of one hour folder
META_KEY = b"raven_compacted_parts"    # metadata entry: JSON list of merged part names

# Columns that identify one event, per stream (same keys as the collector's Dedupe).
# Two collectors can run side by side for a while (e.g. during an update without a
# gap): then the same event is stored twice, and compaction keeps only the copy that
# arrived first. depth_snapshot has no key: every snapshot is kept.
EVENT_KEY = {
    "bookTicker": ["update_id"],
    "aggTrade": ["agg_id"],
    "depth": ["first_update_id", "final_update_id"],
    "markPrice": ["ts_exchange"],
    "forceOrder": ["trade_time", "side", "qty", "price", "cum_filled_qty"],
}


def drop_duplicates(table: pa.Table, stream: str) -> pa.Table:
    """Keep the first-arrived copy of every event (table must be sorted by ts_local)."""
    keys = EVENT_KEY.get(stream)
    if not keys or table.num_rows == 0:
        return table
    indexed = table.select(keys).append_column("_row", pa.array(range(table.num_rows), pa.int64()))
    # row number of the first copy of each event, back in arrival order
    first = indexed.group_by(keys, use_threads=False).aggregate([("_row", "min")])["_row_min"]
    first = pc.take(first, pc.sort_indices(first))
    return table.take(first)


def hour_start(folder: Path) -> datetime:
    """'.../date=2026-11-30/hour=13' -> 2026-11-30 13:00 UTC."""
    date = folder.parent.name.split("=", 1)[1]
    hour = int(folder.name.split("=", 1)[1])
    return datetime.strptime(date, "%Y-%m-%d").replace(hour=hour, tzinfo=timezone.utc)


def parts_already_merged(compact: Path) -> set[str]:
    """Names of the parts recorded inside an existing compact file."""
    if not compact.exists():
        return set()
    meta = pq.read_schema(compact).metadata or {}
    return set(json.loads(meta.get(META_KEY, b"[]")))


Input = tuple  # (min ts_local, max ts_local, read function)


def time_ranges(compact: Path, new_parts: list[Path]) -> tuple[list[Input], list[pa.Schema]]:
    """Every input as (min ts, max ts, reader); empty inputs are left out."""
    inputs, schemas = [], []

    def add(read, ts):
        if len(ts) and ts.null_count < len(ts):
            lo_hi = pc.min_max(ts)
            inputs.append((lo_hi["min"].as_py(), lo_hi["max"].as_py(), read))

    if compact.exists():
        old = pq.ParquetFile(compact)
        schemas.append(old.schema_arrow.remove_metadata())
        for i in range(old.num_row_groups):
            ts = old.read_row_group(i, columns=["ts_local"])["ts_local"]
            add(lambda i=i: pq.ParquetFile(compact).read_row_group(i).replace_schema_metadata(None), ts)
    for p in new_parts:
        schemas.append(pq.read_schema(p).remove_metadata())
        add(lambda p=p: pq.read_table(p), pq.read_table(p, columns=["ts_local"])["ts_local"])
    return inputs, schemas


def overlapping_groups(inputs: list[Input]) -> list[list[Input]]:
    """Group inputs whose time ranges overlap; groups come out in time order and the
    groups' ranges do not overlap, so writing them one after another stays sorted."""
    groups, group_end = [], None
    for item in sorted(inputs, key=lambda x: (x[0], x[1])):
        if groups and item[0] <= group_end:
            groups[-1].append(item)
            group_end = max(group_end, item[1])
        else:
            groups.append([item])
            group_end = item[1]
    return groups


def drop_seen(table: pa.Table, seen: pa.Table | None, keys: list[str]) -> pa.Table:
    """Drop rows whose event key already appeared in the previous piece (an event
    stored by two collectors can fall on both sides of a piece boundary)."""
    if seen is None or seen.num_rows == 0 or table.num_rows == 0:
        return table
    indexed = table.select(keys).append_column("_row", pa.array(range(table.num_rows), pa.int64()))
    kept = indexed.join(seen, keys=keys, join_type="left anti", use_threads=False)["_row"]
    return table.take(pc.take(kept, pc.sort_indices(kept)))   # back in arrival order


def compact_folder(folder: Path, dry_run: bool = False) -> str:
    """Compact one hour folder. Returns a short description of what happened."""
    compact = folder / COMPACT_NAME
    parts = sorted(p for p in folder.glob("part-*.parquet"))
    merged_before = parts_already_merged(compact)

    # 1. parts already inside the compact file (left over by an interrupted run): delete
    leftovers = [p for p in parts if p.name in merged_before]
    new_parts = [p for p in parts if p.name not in merged_before]
    if dry_run:
        return f"{folder}: {len(new_parts)} new parts, {len(leftovers)} leftovers"
    for p in leftovers:
        p.unlink()
    if not new_parts:
        return f"{folder}: nothing new" + (f" (removed {len(leftovers)} leftovers)" if leftovers else "")

    # 2. time range of every input (old compact file by row group, plus the new parts)
    inputs, schemas = time_ranges(compact, new_parts)
    schema = pa.unify_schemas(schemas, promote_options="permissive")
    names = sorted(merged_before | {p.name for p in new_parts})
    meta = dict(schema.metadata or {})
    meta[META_KEY] = json.dumps(names).encode()
    schema = schema.with_metadata(meta)
    stream = folder.parent.parent.name.split("=", 1)[1]
    keys = EVENT_KEY.get(stream)

    # 3. merge overlapping inputs piece by piece into a hidden temporary file
    tmp = folder / f".compact-{time.time_ns()}.tmp"
    rows = dupes = biggest = 0
    seen = None
    try:
        with pq.ParquetWriter(tmp, schema, compression="zstd") as writer:
            for group in overlapping_groups(inputs):
                piece = pa.concat_tables([read().select(schema.names).cast(schema.remove_metadata())
                                          for _, _, read in group]).sort_by("ts_local")
                before = piece.num_rows
                piece = drop_duplicates(piece, stream)
                if keys:
                    piece = drop_seen(piece, seen, keys)
                    seen = piece.select(keys)
                dupes += before - piece.num_rows
                rows += piece.num_rows
                biggest = max(biggest, before)
                writer.write_table(piece, row_group_size=100_000)
                del piece
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

    # 4. atomic swap: readers see either the old files or the new compact file
    os.replace(tmp, compact)

    # 5. only now delete the parts (they are inside compact.parquet)
    for p in new_parts:
        p.unlink()
    return (f"{folder}: merged {len(new_parts)} parts -> {rows} rows "
            f"({dupes} duplicates dropped, largest piece {biggest} rows)")


def main():
    ap = argparse.ArgumentParser(description="Merge finished hours into one sorted file.")
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--min-age-hours", type=float, default=2,
                    help="only compact hours that ended at least this long ago")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    limit = datetime.now(timezone.utc) - timedelta(hours=args.min_age_hours)
    folders = sorted(args.data_dir.glob("venue=*/stream=*/date=*/hour=*"))
    done = 0
    for folder in folders:
        end_of_hour = hour_start(folder) + timedelta(hours=1)
        if end_of_hour > limit:
            continue                    # too recent: the collector may still write here
        if not any(folder.glob("part-*.parquet")):
            continue                    # already compacted, nothing new
        print(compact_folder(folder, args.dry_run), flush=True)
        done += 1
    print(f"done: {done} hour folders processed")


if __name__ == "__main__":
    main()
