# cryptofeed 3.0.5 against our recorder: one hour of trades (11 Dec 2026)

Same server, same hour (16:59-17:59 UTC), BTC on Bybit and OKX, spot and perpetual. Our
recorder is `collector/venues.py` (service raven-venues); cryptofeed ran in its own folder and
Python environment (`record_cryptofeed.py`), then `compare.py` matched trades by id.
Peak memory of cryptofeed: 77 MB.

| | Bybit spot | Bybit perp | OKX spot | OKX perp |
|---|---:|---:|---:|---:|
| Trades, cryptofeed | 63,553 | 171,941 | 19,070 | 247,485 |
| Trades, ours | 63,553 | 171,941 | 13,819 | 137,524 |
| Ours missing from cryptofeed | 0 | 0 | 0 | 0 |
| Price disagreements | 0 | 0 | 0 | 0 |
| Volume, BTC, cryptofeed | 779.74 | 3,553.32 | 329.86 | 6,647.81 (*) |
| Volume, BTC, ours | 779.74 | 3,553.32 | 329.86 | 6,647.81 |
| Arrival, cryptofeed minus ours, median ms | -0.3 | -18.8 | +1.8 | +3.3 |
| Arrival, 5th to 95th percentile, ms | -11.7 to +1.7 | -22.8 to +0.9 | -13.5 to +17.3 | -5.9 to +22.0 |

(*) cryptofeed reports OKX perpetual sizes in contracts (0.01 BTC); the raw output was
664,780.98 and is shown here converted. Anyone using cryptofeed on OKX swaps must convert.

## Reading

- **Bybit:** identical data, trade by trade.
- **OKX:** same volume to the satoshi, but cryptofeed subscribes to `trades-all` (one row per
  fill) while we use `trades` (fills at one price aggregated). Its extra rows and the size
  differences on matched ids are this aggregation, not errors.
- **Timing:** on the Bybit perpetual cryptofeed received trades 19 ms earlier (median). Our
  connection there also carries tickers and liquidations; the cause is not established yet.
  On OKX ours was a few ms earlier, but the two use different endpoints (public vs business).
- **Not compared yet:** best bid/ask and deep books.

Decision proposed: use cryptofeed's parsers for trades, with the OKX contract conversion and our
redundant connections and deduplication on top; keep our own bbo and book code until compared.
