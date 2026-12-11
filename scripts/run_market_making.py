"""Replay Avellaneda–Stoikov variants with a saved five-second forecast."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import hftbacktest as hft
import numpy as np
import pandas as pd

from compare_hftbacktest import QUEUES_MODELS, ASBaseline, as_quotes, load_window
from hftbacktest_glft import run
from raven.as_calibration import ASQuotes
from raven.features import S
from raven.io import to_us
from raven.replay import ReplayConfig
from raven.submission import protect_exposed_side


@dataclass(frozen=True)
class AdjustedQuotes:
    base: ASQuotes
    config: ReplayConfig
    inventory_cost: float = 0.0
    protection_bps: float | None = None

    def prices(self, mid, inventory, sigma, shift, inventory_penalty):
        bid, ask = self.base.prices(mid, inventory, sigma, shift, inventory_penalty)
        if self.protection_bps is not None:
            bid, ask = self.base.prices(mid, inventory, sigma, 0.0, inventory_penalty)
            threshold = mid * self.config.signal_multiplier * self.protection_bps / 10_000
            return protect_exposed_side(bid, ask, shift, threshold)
        return (bid - self.inventory_cost * (2 * inventory + self.config.size),
                ask + self.inventory_cost * (self.config.size - 2 * inventory))


class LiveSigmaAS:
    """AS quotes with sigma from the replay's per-second EWMA (run(..., dynamic=True))."""

    def __init__(self, gamma, k, size):
        self.gamma, self.k, self.size = gamma, k, size

    def prices(self, mid, inventory, sigma, shift, inventory_penalty):
        return ASQuotes(sigma, self.gamma, 10, self.size, self.k)(mid, inventory, shift)


def setting_quotes(window, setting, config):
    """Quotes for one setting: dict(multiplier, k, skew_bps, live_sigma)."""
    _, mid, sigma, _ = window
    gamma = mid * setting["skew_bps"] / (10_000 * config.limit * sigma**2 * 10)
    if setting["live_sigma"]:
        return LiveSigmaAS(gamma, setting["k"], config.size), True
    return ASBaseline(sigma, gamma, 10, config.size, setting["k"]), False


def scaled(signal, multiplier):
    # run() applies ReplayConfig.signal_multiplier (0.25): rescale to the requested multiplier.
    factor = multiplier / ReplayConfig().signal_multiplier
    return {t: v * factor for t, v in signal.items()}


def quote_replay(data, predictions, start, end, *, forecast_column="gam", queue=None,
                 adverse_controls=False, control_width=1.5, calibration_widths=(),
                 one_sided_threshold_bp=None, comparison_column=None, drift_control_widths=(),
                 setting=None, curve_widths=()):
    """Run the AS forecasts and controls through HftBacktest on the same recorded events.

    setting adds the variant as_selected; curve_widths adds no-forecast controls control_<width>,
    the curve that prices a variant's volume.
    """
    if hft.__version__ != "2.4.4":
        raise ValueError("This replay uses HftBacktest 2.4.4.")
    if end <= start or start % S or end % S or queue not in (*QUEUES_MODELS, None):
        raise ValueError("Use increasing, whole-second times and a supported HftBacktest queue.")

    selected = predictions.loc[predictions["horizon_s"].eq(5)].set_index("t")
    current = selected.loc[(selected.index >= start) & (selected.index < end)]
    signal = current.loc[np.isfinite(current[forecast_column]), forecast_column].to_dict()
    if not signal or not current.index.is_unique:
        raise ValueError("The replay needs unique, aligned five-second predictions.")
    neutral = dict.fromkeys(signal, 0.0)
    window = load_window(hft, data, start, end)
    events, mid, _, markout = window
    config = ReplayConfig()
    base = as_quotes(window, config)
    inventory = AdjustedQuotes(base, config, inventory_cost=mid * 0.25 / (2 * 1e4 * config.limit))
    variants = [
        ("as_zero_drift", base, neutral, 0.0),
        ("as_with_drift", base, signal, 0.0),
        ("extended_as_with_drift", inventory, signal, 0.0),
        ("as_wider_zero_drift", base, neutral, control_width),
    ]
    if adverse_controls:
        protected = AdjustedQuotes(base, config, protection_bps=1.0)
        variants.extend([("as_wider_with_drift", base, signal, control_width),
                         ("as_wider_protect_exposed_side", protected, signal, control_width)])
    if calibration_widths:
        variants = [variants[1], *((f"width_{width:g}", base, neutral, width)
                                   for width in calibration_widths)]
    if one_sided_threshold_bp is not None:
        threshold = AdjustedQuotes(base, config, protection_bps=one_sided_threshold_bp)
        variants.append(("as_three_actions", threshold, signal, 0.0))
    if comparison_column is not None:
        comparison = current.loc[np.isfinite(current[comparison_column]), comparison_column].to_dict()
        if signal.keys() != comparison.keys():
            raise ValueError("Both forecasts must be available on the same replay seconds.")
        variants.append(("as_comparison_drift", base, comparison, 0.0))
        variants.extend((f"gam_width_{width:g}", base, signal, width)
                        for width in drift_control_widths if width > 0)
    variants = [(name, quotes, values, False, width) for name, quotes, values, width in variants]
    if setting is not None:
        quotes, live = setting_quotes(window, setting, config)
        variants.append(("as_selected", quotes, scaled(signal, setting["multiplier"]), live, 0.0))
    variants.extend((f"control_{width:g}", base, neutral, False, width) for width in curve_widths)
    rows = [dict(variant=name, **run(hft, events, start * 1000, end * 1000, quotes, model, values,
                                     live, False, 0.0, widening=width, markout_mids=markout,
                                     partial_fills=False))
            for model in ((queue,) if queue else QUEUES_MODELS)
            for name, quotes, values, live, width in variants]
    return pd.DataFrame(rows).rename(columns={
        "btc": "fill_qty", "net_usdt": "net", "gross_usdt": "gross",
        "turnover_usdt": "turnover", "markout_5_bps": "markout_5",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--forecast-column", default="gam")
    parser.add_argument("--start", type=to_us, required=True)
    parser.add_argument("--end", type=to_us, required=True)
    parser.add_argument("--queue", choices=QUEUES_MODELS, help="Defaults to both queue assumptions.")
    parser.add_argument("--adverse-controls", action="store_true",
                        help="Also test drift and one-sided adverse-selection protection with wider quotes.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = quote_replay(args.data, pd.read_parquet(args.predictions), args.start, args.end,
                           forecast_column=args.forecast_column, queue=args.queue,
                           adverse_controls=args.adverse_controls)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False)
    print(results[["queue", "variant", "fill_qty", "net", "markout_5", "max_inventory"]]
          .round(5).to_string(index=False))


if __name__ == "__main__":
    main()
