# crypto-mm-lab

[![tests](https://github.com/lancellottimatteo19/crypto-mm-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/lancellottimatteo19/crypto-mm-lab/actions/workflows/tests.yml)

Tools for one question I keep asking on crypto venues: **does a short-horizon forecast make a
market maker money once queue position, latency, fees and adverse selection are counted?**

The tools are small and independent. Each one solves a problem I met in a real project, and each
is tested. They form one pipeline:

```
record (several venues, redundant connections, no duplicates)
  -> rebuild the order book and check data quality
  -> forecast the mid price 5 s and 30 s ahead, using only data already received
  -> replay several quoting strategies on the same forecast (HftBacktest, two queue models, latency)
  -> judge every variant together (Rademacher bound, walk-forward)
```

## The result that started it

On Binance BTCUSDT, a 5-second forecast explained 3.8% of price moves on a holdout evaluated once
(2.5% without two blocks with late data). Used to shift a market maker's quotes it saved only
5 to 10 USDT at equal volume on a loss of about 440: not distinguishable from zero.

![Net result against traded volume](docs/loss_against_volume.png)

The grey line is what quotes without a forecast lose at each volume; the forecast's value is the
distance above it. The full study, with every decision in order, is my Raven BTC challenge entry.

## What is in it

| Folder | What it does | Origin |
|---|---|---|
| `collector/` | Live recorder: redundant WebSocket connections per stream, set-based deduplication keeping the earliest copy, safe file rotation, hourly compaction to Parquet. Binance spot and USD-M, plus Bybit, OKX, Bitget, Coinbase, Kraken and Hyperliquid in `venues.py`, and Deribit BTC options (tickers with implied vols and greeks, trades, index, DVOL) in `deribit_options.py` | Raven BTC challenge |
| `src/raven/io.py`, `book.py`, `deepbook.py`, `quality.py` | Fast reader, order-book rebuild from snapshots and diffs (99.997% valid on spot), data-quality report | Raven |
| `src/raven/features.py`, `model.py`, `flow.py`, `hawkes.py` | Features as of receive time, Ridge with purged and embargoed cross-validation, Hawkes order-flow intensity | Raven |
| `src/raven/glft.py`, `as_calibration.py`, `queue_priority.py` | Avellaneda-Stoikov and GLFT quotes, fill-rate calibration, conservative queue position | Raven |
| `scripts/forecast_strategies.py` | Several quoting strategies on one saved forecast, all through the same HftBacktest replay. A new strategy is one entry in a list | new |
| `src/raven/eval/` | Rademacher Anti-Serum bound on every variant at once, walk-forward selection, race score | Perpetual Alpha 2026 |

Related research, public: [hyperliquid-market-making](https://github.com/lancellottimatteo19/hyperliquid-market-making)
(adverse selection in a live Hyperliquid competition) and
[market-making-avellaneda-stoikov](https://github.com/lancellottimatteo19/market-making-avellaneda-stoikov)
(a two-venue Monte Carlo of the same mechanism, calibrated on real data).

## Run it

Python 3.11 or newer. The sample in `sample_data/` is six minutes of public Binance BTCUSDT
messages: enough to run every step, too short for its numbers to mean anything.

```bash
python -m venv .venv
source .venv/bin/activate              # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,collector,market-making]" -r collector/requirements.txt
python -m pytest -q tests collector

python scripts/run_forecast.py --data sample_data --start 2026-12-01T14:45:10Z \
    --split 2026-12-01T14:49:30Z --end 2026-12-01T14:51:30Z --out data/sample_run
python scripts/forecast_strategies.py --data sample_data \
    --predictions data/sample_run/predictions.parquet \
    --start 2026-12-01T14:49:30Z --end 2026-12-01T14:50:59Z --out data/sample_run/strategies.csv
```

## Rules the code keeps

- **Two clocks on every message.** Features and decisions use the local receive time only; the
  exchange time is used to measure delay.
- **Same replay for every strategy.** Strategies differ only in their quotes; events, queue model,
  latency and fees are shared.
- **Every variant tried is counted.** Results go to `raven.eval` together, so the bound pays for
  the search.
- **Moving code must not move numbers.** When code moves, a test checks that the old and new paths
  give the same result (`tests/test_forecast_strategies.py`).

## Status

Work in progress. Next: a single recorder on top of cryptofeed parsers, tested against the current
one on the same hour of data before it replaces anything.
