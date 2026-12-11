"""Quick look at what the collector has written: rows, time span and rate per venue/stream.

Usage: python check_data.py [data_dir]
"""
import sys
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.dataset as ds

data = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
for vdir in sorted(data.glob("venue=*")):
    for sdir in sorted(vdir.glob("stream=*")):
        t = ds.dataset(sdir, format="parquet", partitioning="hive").to_table(columns=["ts_local"])
        if t.num_rows == 0:
            continue
        lo, hi = pc.min(t["ts_local"]).as_py(), pc.max(t["ts_local"]).as_py()
        hours = (hi - lo) / 3.6e9
        rate = t.num_rows / max((hi - lo) / 1e6, 1)
        print(f"{vdir.name[6:]:14} {sdir.name[7:]:15} rows={t.num_rows:>11,}  span={hours:7.2f} h  {rate:8.1f} msg/s")
