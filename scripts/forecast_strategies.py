"""Several quoting strategies driven by the same saved forecast, replayed on the same events.

A strategy is a name, a way to build its quotes for a replay window, whether it uses the
forecast, and an optional extra width. Adding a strategy means adding one entry to
STRATEGIES; every strategy then goes through the same HftBacktest replay, so their results
can be compared fairly (and passed together to raven.eval for the RAS bound).

    python scripts/forecast_strategies.py --data sample_data \
        --predictions data/sample_run/predictions.parquet \
        --start 2026-12-01T14:49:30Z --end 2026-12-01T14:50:59Z --out data/sample_run/strategies.csv
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import hftbacktest as hft
import numpy as np
import pandas as pd

from compare_hftbacktest import QUEUES_MODELS, as_quotes, load_window
from hftbacktest_glft import run
from raven.features import S
from raven.io import to_us
from raven.replay import ReplayConfig
from run_market_making import AdjustedQuotes


@dataclass(frozen=True)
class ForecastStrategy:
    """One way of turning the forecast into quotes.

    make_quotes(window, config) returns an object with
    prices(mid, inventory, sigma, shift, inventory_penalty) -> (bid, ask), as the replay expects.
    """
    name: str
    make_quotes: Callable
    uses_forecast: bool = True
    width: float = 0.0


def _base(window, config):
    return as_quotes(window, config)


def _with_inventory_cost(window, config):
    mid = window[1]
    return AdjustedQuotes(_base(window, config), config,
                          inventory_cost=mid * 0.25 / (2 * 1e4 * config.limit))


def _protected(threshold_bps):
    def make(window, config):
        return AdjustedQuotes(_base(window, config), config, protection_bps=threshold_bps)
    return make


CONTROL_WIDTH = 1.5

STRATEGIES = [
    ForecastStrategy("as_zero_drift", _base, uses_forecast=False),
    ForecastStrategy("as_with_drift", _base),
    ForecastStrategy("extended_as_with_drift", _with_inventory_cost),
    ForecastStrategy("as_wider_zero_drift", _base, uses_forecast=False, width=CONTROL_WIDTH),
    ForecastStrategy("as_wider_with_drift", _base, width=CONTROL_WIDTH),
    ForecastStrategy("as_wider_protect_exposed_side", _protected(1.0), width=CONTROL_WIDTH),
    ForecastStrategy("as_three_actions", _protected(1.0)),
]


def five_second_signal(predictions, start, end, column):
    """The saved five-second forecast on whole seconds in [start, end), as {time_us: value}."""
    selected = predictions.loc[predictions["horizon_s"].eq(5)].set_index("t")
    current = selected.loc[(selected.index >= start) & (selected.index < end)]
    signal = current.loc[np.isfinite(current[column]), column].to_dict()
    if not signal or not current.index.is_unique:
        raise ValueError("The replay needs unique, aligned five-second predictions.")
    return signal


def replay_strategies(data, predictions, start, end, strategies=STRATEGIES, *,
                      forecast_column="gam", queue=None):
    """Replay every strategy on the same events, under each queue assumption."""
    if hft.__version__ != "2.4.4":
        raise ValueError("This replay uses HftBacktest 2.4.4.")
    if end <= start or start % S or end % S or queue not in (*QUEUES_MODELS, None):
        raise ValueError("Use increasing, whole-second times and a supported HftBacktest queue.")
    names = [s.name for s in strategies]
    if len(set(names)) != len(names):
        raise ValueError("Strategy names must be unique.")
    signal = five_second_signal(predictions, start, end, forecast_column)
    neutral = dict.fromkeys(signal, 0.0)
    window = load_window(hft, data, start, end)
    events, _, _, markout = window
    config = ReplayConfig()
    built = [(s, s.make_quotes(window, config)) for s in strategies]
    rows = [dict(variant=s.name, **run(hft, events, start * 1000, end * 1000, quotes, model,
                                       signal if s.uses_forecast else neutral, False, False, 0.0,
                                       widening=s.width, markout_mids=markout, partial_fills=False))
            for model in ((queue,) if queue else QUEUES_MODELS)
            for s, quotes in built]
    return pd.DataFrame(rows).rename(columns={
        "btc": "fill_qty", "net_usdt": "net", "gross_usdt": "gross",
        "turnover_usdt": "turnover", "markout_5_bps": "markout_5",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--forecast-column", default="gam")
    parser.add_argument("--start", type=to_us, required=True)
    parser.add_argument("--end", type=to_us, required=True)
    parser.add_argument("--queue", choices=QUEUES_MODELS, help="Defaults to both queue assumptions.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = replay_strategies(args.data, pd.read_parquet(args.predictions), args.start, args.end,
                               forecast_column=args.forecast_column, queue=args.queue)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print(result[["variant", "queue", "fill_qty", "net", "gross", "markout_5"]].to_string(index=False))


if __name__ == "__main__":
    main()
