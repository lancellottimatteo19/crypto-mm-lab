"""Record Deribit option tickers and trades with cryptofeed, to check collector/deribit_options.py.

Our recorder uses the incremental ticker (only changed fields, at most once a second) and
rebuilds full rows; cryptofeed uses the full ticker every 100 ms. Where both have a row with
the same Deribit timestamp the values must be identical. Trades must have the same ids.

The options to follow are taken from the latest data of our recorder (the same strikes),
so run this while raven-deribit is running:

    python record_cryptofeed_deribit.py --data /home/raven/data --n 20 --out cf_deribit --seconds 3600
"""
import argparse
import asyncio
import csv
import gzip
import resource
from pathlib import Path

import pyarrow.dataset as ds
from cryptofeed import FeedHandler
from cryptofeed.defines import TICKER, TRADES
from cryptofeed.exchanges import Deribit


def latest_instruments(data: Path, n: int) -> list[str]:
    """n options from the most recent hour our recorder wrote (spread over the list)."""
    hours = sorted((data / "venue=deribit" / "stream=opt_ticker").glob("date=*/hour=*"))
    names = sorted(set(ds.dataset(hours[-1], format="parquet").to_table(columns=["symbol"])
                       .column("symbol").to_pylist()))
    step = max(1, len(names) // n)
    return names[::step][:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seconds", type=int, default=3600)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    names = latest_instruments(args.data, args.n)
    (args.out / "instruments.txt").write_text("\n".join(names) + "\n")
    to_std = {v: k for k, v in Deribit.symbol_mapping().items()}   # Deribit name -> cryptofeed name
    symbols = [to_std[n] for n in names]
    print(f"following {len(names)} options, e.g. {names[0]} = {symbols[0]}")

    tick_f = gzip.open(args.out / "ticker.csv.gz", "wt", newline="")
    trade_f = gzip.open(args.out / "trade.csv.gz", "wt", newline="")
    tick_w, trade_w = csv.writer(tick_f), csv.writer(trade_f)
    tick_w.writerow(["instrument", "ts_ms", "receipt", "bid_px", "bid_qty", "ask_px", "ask_qty",
                     "mark_px", "bid_iv", "ask_iv", "mark_iv", "delta", "gamma", "vega",
                     "underlying_px"])
    trade_w.writerow(["instrument", "trade_id", "side", "price", "qty", "ts", "receipt"])

    async def on_ticker(t, receipt):
        d = t.raw["params"]["data"]          # the full Deribit ticker
        g = d.get("greeks", {})
        tick_w.writerow([d["instrument_name"], d["timestamp"], receipt, d.get("best_bid_price"),
                         d.get("best_bid_amount"), d.get("best_ask_price"), d.get("best_ask_amount"),
                         d.get("mark_price"), d.get("bid_iv"), d.get("ask_iv"), d.get("mark_iv"),
                         g.get("delta"), g.get("gamma"), g.get("vega"), d.get("underlying_price")])

    async def on_trade(t, receipt):
        trade_w.writerow([t.raw["instrument_name"], t.id, t.side, t.price, t.amount, t.timestamp,
                          receipt])

    handler = FeedHandler()
    handler.add_feed(Deribit(symbols=symbols, channels=[TICKER, TRADES],
                             callbacks={TICKER: on_ticker, TRADES: on_trade}))

    async def run():
        async def stop_later():
            await asyncio.sleep(args.seconds)
            handler.request_stop()
        timer = asyncio.create_task(stop_later())
        await handler.run_async()
        timer.cancel()

    asyncio.run(run())
    tick_f.close()
    trade_f.close()
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    (args.out / "run.txt").write_text(f"seconds {args.seconds}\npeak_rss_mb {peak_mb:.0f}\n")
    print(f"done: peak memory {peak_mb:.0f} MB")


if __name__ == "__main__":
    main()
