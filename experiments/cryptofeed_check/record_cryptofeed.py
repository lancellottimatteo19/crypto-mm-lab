"""Record Bybit and OKX BTC trades and tickers with cryptofeed, to compare with collector/venues.py.

Writes one gzip CSV line per event, so memory stays flat. Every line has the venue's time and
cryptofeed's receipt time; on the same server they can be compared with the ts_local of our
own recorder, which runs at the same time.

    python record_cryptofeed.py --out cf_data --seconds 3600
"""
import argparse
import asyncio
import csv
import gzip
import resource
import time
from pathlib import Path

from cryptofeed import FeedHandler
from cryptofeed.defines import TICKER, TRADES
from cryptofeed.exchanges import OKX, Bybit

SYMBOLS = ["BTC-USDT", "BTC-USDT-PERP"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=3600)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    files = {}

    def writer(kind):
        if kind not in files:
            handle = gzip.open(args.out / f"{kind}.csv.gz", "wt", newline="")
            files[kind] = (handle, csv.writer(handle))
        return files[kind][1]

    async def on_trade(t, receipt):
        writer("trade").writerow([t.exchange, t.symbol, t.id, t.side, t.price, t.amount,
                                  t.timestamp, receipt])

    async def on_ticker(t, receipt):
        writer("ticker").writerow([t.exchange, t.symbol, t.bid, t.ask, t.timestamp, receipt])

    handler = FeedHandler()
    callbacks = {TRADES: on_trade, TICKER: on_ticker}
    handler.add_feed(Bybit(symbols=SYMBOLS, channels=[TRADES, TICKER], callbacks=callbacks))
    handler.add_feed(OKX(symbols=SYMBOLS, channels=[TRADES, TICKER], callbacks=callbacks))

    async def run():
        async def stop_later():
            await asyncio.sleep(args.seconds)
            handler.request_stop()
        timer = asyncio.create_task(stop_later())
        await handler.run_async()
        timer.cancel()

    asyncio.run(run())
    for handle, _ in files.values():
        handle.close()
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    (args.out / "run.txt").write_text(f"seconds {args.seconds}\npeak_rss_mb {peak_mb:.0f}\n")
    print(f"done: peak memory {peak_mb:.0f} MB")

if __name__ == "__main__":
    main()
