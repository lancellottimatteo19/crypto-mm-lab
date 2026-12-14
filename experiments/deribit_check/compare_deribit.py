"""Compare our Deribit recorder with the cryptofeed recording of the same hour.

    python compare_deribit.py --data /home/raven/data --cf cf_deribit

Trades: same trade ids for the followed options (first and last minute left out).
Tickers: for every cryptofeed ticker whose Deribit timestamp equals one of ours, each
field must be identical (our rows are rebuilt from incremental changes, so this checks
the rebuild). Also: how late our row is compared with cryptofeed's 100 ms ticker.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

FIELDS = ["bid_px", "bid_qty", "ask_px", "ask_qty", "mark_px", "bid_iv", "ask_iv", "mark_iv",
          "delta", "gamma", "vega", "underlying_px"]


def ours(data: Path, stream: str, names, t0_us, t1_us) -> pd.DataFrame:
    d = ds.dataset(data / "venue=deribit" / f"stream={stream}", format="parquet",
                   partitioning="hive")
    f = (ds.field("ts_local") >= t0_us) & (ds.field("ts_local") <= t1_us) & ds.field("symbol").isin(names)
    return d.to_table(filter=f).to_pandas()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--cf", type=Path, required=True)
    args = ap.parse_args()
    names = args.cf.joinpath("instruments.txt").read_text().split()
    cft = pd.read_csv(args.cf / "trade.csv.gz")
    cfk = pd.read_csv(args.cf / "ticker.csv.gz")
    t0 = int(cfk["receipt"].min() * 1e6) + 60_000_000          # leave out the first and last minute
    t1 = int(cfk["receipt"].max() * 1e6) - 60_000_000
    out = []

    # ---- trades
    ot = ours(args.data, "opt_trade", names, t0 - 120_000_000, t1 + 120_000_000)
    cft = cft[(cft["receipt"] * 1e6 >= t0) & (cft["receipt"] * 1e6 <= t1)]
    a, b = set(ot["trade_id"].astype(str)), set(cft["trade_id"].astype(str))
    out.append(f"trades: cryptofeed {len(b)}, also in ours {len(b & a)}, missing in ours {len(b - a)}")
    if len(b & a):
        m = cft.assign(trade_id=cft["trade_id"].astype(str)).merge(
            ot.assign(trade_id=ot["trade_id"].astype(str)), on="trade_id")
        lag = m["ts_local"] / 1e3 - m["receipt"] * 1e3
        out.append(f"  arrival ours - cryptofeed, ms: median {lag.median():.1f}, "
                   f"p95 {lag.quantile(.95):.1f}")
        for col in ("price", "qty"):          # _x = cryptofeed, _y = ours
            out.append(f"  {col} equal: {np.isclose(m[col + '_x'], m[col + '_y']).mean():.4%}")

    # ---- tickers
    ok = ours(args.data, "opt_ticker", names, t0, t1)
    ok["ts_ms"] = ok["ts_exchange"] // 1000
    cfk = cfk[(cfk["receipt"] * 1e6 >= t0) & (cfk["receipt"] * 1e6 <= t1)]
    same = cfk.drop_duplicates(["instrument", "ts_ms"]).merge(
        ok, left_on=["instrument", "ts_ms"], right_on=["symbol", "ts_ms"], suffixes=("_cf", ""))
    out.append(f"tickers: ours {len(ok)}, cryptofeed {len(cfk)}, same Deribit timestamp {len(same)}")
    for f in FIELDS:
        x, y = same[f + "_cf"].astype(float), same[f].astype(float)
        both_nan = x.isna() & y.isna()
        eq = both_nan | np.isclose(x, y, rtol=1e-9, atol=1e-12)
        out.append(f"  {f:14s} identical {eq.mean():.4%}  ({(~eq).sum()} differ)")
    # how stale our latest row is when cryptofeed sees a new value
    ok = ok.sort_values("ts_exchange")
    cfk = cfk.assign(ts_us=cfk["ts_ms"] * 1000).sort_values("ts_us")
    asof = pd.merge_asof(cfk, ok[["symbol", "ts_exchange", "mark_iv"]], left_on="ts_us",
                         right_on="ts_exchange", left_by="instrument", right_by="symbol",
                         suffixes=("_cf", ""))
    age = (asof["ts_us"] - asof["ts_exchange"]) / 1e3
    out.append(f"age of our latest row at each cryptofeed ticker, ms: median {age.median():.0f}, "
               f"p95 {age.quantile(.95):.0f}, max {age.max():.0f}")
    diff = (asof["mark_iv_cf"] - asof["mark_iv"]).abs()
    out.append(f"  |mark_iv difference| at that moment, vol points: median {diff.median():.3f}, "
               f"p99 {diff.quantile(.99):.3f}")
    text = "\n".join(out)
    print(text)
    (args.cf / "comparison.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
