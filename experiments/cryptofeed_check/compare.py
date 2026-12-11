"""Compare the cryptofeed recording with our own (collector/venues.py) over the same interval.

For each venue: trades seen by both, by one only, price and size disagreements, traded volume,
and the arrival-time difference on the same server (negative = cryptofeed received it first).

    python compare.py --cf cf_data --ours /home/raven/data
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

# cryptofeed (exchange, symbol) -> (our venue folder, multiplier from sizes to BTC, applied to both sides)
VENUES = {
    ("BYBIT", "BTC-USDT"): ("bybit_spot", 1.0),
    ("BYBIT", "BTC-USDT-PERP"): ("bybit_linear", 1.0),
    ("OKX", "BTC-USDT"): ("okx_spot", 1.0),
    ("OKX", "BTC-USDT-PERP"): ("okx_swap", 0.01),   # both sides in contracts of 0.01 BTC (cryptofeed 3.0.5 does not convert)
}


def load_cf(folder):
    cols = ["exchange", "symbol", "trade_id", "side", "price", "qty", "ts_exchange_s", "receipt_s"]
    cf = pd.read_csv(folder / "trade.csv.gz", names=cols, dtype={"trade_id": str})
    cf["ts_local"] = (cf["receipt_s"] * 1e6).round().astype("int64")
    return cf


def load_ours(root, venue, first_us, last_us):
    days = pd.date_range(pd.to_datetime(first_us, unit="us").normalize(),
                         pd.to_datetime(last_us, unit="us").normalize()).strftime("%Y-%m-%d").tolist()
    folder = root / f"venue={venue}" / "stream=trade"
    dataset = ds.dataset(folder, format="parquet", partitioning="hive")
    table = dataset.to_table(columns=["ts_local", "trade_id", "price", "qty"],
                             filter=ds.field("date").isin(days)
                             & (ds.field("ts_local") >= first_us) & (ds.field("ts_local") <= last_us))
    ours = table.to_pandas()
    # keep the earliest copy of each trade, as the research reader does
    return ours.sort_values("ts_local").drop_duplicates("trade_id", keep="first")


def compare(cf, ours, multiplier, margin_us=5_000_000):
    start, end = cf["ts_local"].min() + margin_us, cf["ts_local"].max() - margin_us
    cf = cf[(cf.ts_local >= start) & (cf.ts_local <= end)].drop_duplicates("trade_id")
    ours = ours[(ours.ts_local >= start) & (ours.ts_local <= end)]
    cf = cf.assign(qty=cf.qty * multiplier)
    both = cf.merge(ours, on="trade_id", suffixes=("_cf", "_ours"))
    delay_ms = (both.ts_local_cf - both.ts_local_ours) / 1000
    return dict(
        minutes=round((end - start) / 60e6, 1),
        trades_cf=len(cf), trades_ours=len(ours), in_both=len(both),
        only_cf=len(cf) - len(both), only_ours=len(ours) - len(both),
        price_mismatch=int((~np.isclose(both.price_cf, both.price_ours)).sum()),
        size_mismatch=int((~np.isclose(both.qty_cf, both.qty_ours * multiplier)).sum()),
        volume_cf_btc=round(cf.qty.sum(), 4), volume_ours_btc=round(ours.qty.sum() * multiplier, 4),
        arrival_diff_ms_median=round(delay_ms.median(), 2) if len(both) else None,
        arrival_diff_ms_p05=round(delay_ms.quantile(.05), 2) if len(both) else None,
        arrival_diff_ms_p95=round(delay_ms.quantile(.95), 2) if len(both) else None,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cf", type=Path, required=True)
    parser.add_argument("--ours", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    cf = load_cf(args.cf)
    rows = []
    for (exchange, symbol), (venue, multiplier) in VENUES.items():
        part = cf[(cf.exchange == exchange) & (cf.symbol == symbol)]
        if part.empty:
            rows.append(dict(venue=venue, note="no cryptofeed trades"))
            continue
        ours = load_ours(args.ours, venue, part.ts_local.min(), part.ts_local.max())
        rows.append(dict(venue=venue, **compare(part, ours, multiplier)))
    result = pd.DataFrame(rows).set_index("venue").T
    print(result.to_string())
    if args.out:
        result.to_csv(args.out)


if __name__ == "__main__":
    main()
