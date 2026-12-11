"""Paired Avellaneda–Stoikov / GLFT development replay with a volume control."""

import argparse
import json
import sys
from math import expm1
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from hftbacktest_glft import event_feed, run
from raven.as_calibration import ASQuotes
from raven.book import build_book
from raven.features import S, asof
from raven.glft import GLFTQuotes
from raven.io import load, to_us
from raven.replay import ReplayConfig
from raven.submission import QUEUES, forecast_models


QUEUES_MODELS = ("prudent", "probabilistic")
BASE_WIDTHS = (.05, .2, .5, 1., 2., 3.)
GAMMA = .001


class ReplayDataError(ValueError):
    """A window lacks the market data required by the replay."""


class ASBaseline(ASQuotes):
    def prices(self, mid, inventory, sigma, shift, inventory_penalty):
        return self(mid, inventory, shift)


def gam_forecasts(frame, starts, duration, protocol):
    times = frame["t"].to_numpy()
    target = frame["y_5"].to_numpy()
    inputs = frame[list(QUEUES)]
    ready = (inputs.notna().all(axis=1) & frame["s_quote_age"].le(2)
             & frame["p_quote_age"].le(2)).to_numpy()
    labels = frame["target_age_5"].le(2).to_numpy() & np.isfinite(target)
    step = protocol["refit_s"] * S
    predictions = {}
    with threadpool_limits(limits=2):
        for start in starts:
            activation = starts[0] + (start - starts[0]) // step * step
            cutoff = activation - protocol["lead_s"] * S
            past = ready & labels & (times >= cutoff - protocol["lookback_s"] * S) & (times + 5 * S < cutoff)
            current = ready & (times >= start) & (times < start + duration)
            if not past.any() or not current.any():
                raise ValueError(f"Missing causal GAM inputs for window {start}.")
            model = forecast_models()["gam"].fit(inputs.loc[past], target[past])
            predictions[start] = dict(zip(times[current], model.predict(inputs.loc[current]), strict=True))
    return predictions


def load_window(hft, data, start, end):
    stop = end + 6 * S
    book, _ = build_book(data, "binance_spot", start - 600 * S, stop)
    times = book["ts_local"].to_numpy()
    valid = book["book_valid"].to_numpy()
    first = np.searchsorted(times, start, side="right") - 1
    last = np.searchsorted(times, end, side="right")
    if first < 0 or not valid[first:last].all() or times[-1] < end:
        raise ReplayDataError(f"Invalid or incomplete book in evaluation window {start}.")
    breaks = np.flatnonzero(~valid[:first])
    warm = int(breaks[-1]) + 1 if breaks.size else 0
    if times[warm] > start - 120 * S:
        raise ReplayDataError(f"Want 120 seconds of valid warmup before {start}.")
    mid = ((book["bid_px_1"] + book["ask_px_1"]) / 2).where(book["book_valid"]).to_numpy()
    past = asof(times, mid, np.arange(start - 120 * S, start, S))
    sigma = float(np.std(np.diff(past), ddof=1))
    if not np.isfinite(sigma) or sigma <= 0:
        raise ReplayDataError(f"Invalid warmup volatility at {start}.")
    decisions = np.arange(start + S, end + S, S)
    future = decisions + 5 * S
    future_mid = asof(times, mid, future)
    age = future - asof(times, times, future)
    markout = {t * 1000: m for t, m, a in zip(decisions, future_mid, age, strict=True)
               if np.isfinite(m) and a <= 2 * S}
    trades = load(data, "binance_spot", "aggTrade", int(times[warm]), stop,
                  columns=["price", "qty", "is_buyer_maker"]).to_pandas()
    return event_feed(hft, book.iloc[warm:], trades), float(np.median(past)), sigma, markout


def segments_from_validity(times, valid, start, end, warmup_s=120, min_s=600):
    """Whole-second sub-windows of [start, end] that load_window accepts, split at book gaps.

    A sub-window [a, b] needs every book row with time <= b since the row in force at a to be
    valid, and warmup_s seconds of valid book before a (so sigma has clean history). Pieces
    shorter than min_s are dropped. times are sorted book row times (us), valid their flags.
    """
    times, valid = np.asarray(times), np.asarray(valid, dtype=bool)
    bad = np.flatnonzero(~valid)
    edges = np.r_[-1, bad, len(times)]
    out = []
    for before, after in zip(edges[:-1], edges[1:]):
        if after - before < 2:
            continue                                   # no valid row between two invalid ones
        first_valid = times[before + 1]
        a = max(start, -(-(first_valid + warmup_s * S) // S) * S)
        b = end if after == len(times) else min(end, (times[after] - 1) // S * S)
        if b - a >= min_s * S:
            out.append((int(a), int(b)))
    return out


def valid_segments(data, start, end, warmup_s=120, min_s=600):
    """Sub-windows of a replay block with a continuous valid Binance spot book."""
    book, _ = build_book(data, "binance_spot", start - 600 * S, end + 6 * S)
    if not len(book) or book["ts_local"].iat[-1] < end:
        return []
    return segments_from_validity(book["ts_local"].to_numpy(), book["book_valid"].to_numpy(),
                                  start, end, warmup_s, min_s)


def glft_from_width(width, target_skew, sigma, size):
    # Invert c1 for k and use c2's A^(-1/2) dependence to match the inventory skew.
    # These are scenario coefficients chosen by the replay, not an empirical fill-rate fit.
    decay = GAMMA * size / expm1(GAMMA * size * width)
    unit = GLFTQuotes(1., decay, GAMMA, size)
    rate = (unit.risk_coefficient * sigma / target_skew)**2
    return GLFTQuotes(rate, decay, GAMMA, size)


def evaluate_window(hft, window, start, duration, variants, partial_fills):
    events, _, _, markout = window
    return [dict(variant=name, start_us=start, widening=widening, **run(
        hft, events, start * 1000, (start + duration) * 1000, quotes, queue, forecast,
        dynamic, False, 0., widening=widening, markout_mids=markout, partial_fills=partial_fills))
        for queue in QUEUES_MODELS
        for name, quotes, forecast, dynamic, widening in variants]


def as_quotes(window, config):
    _, mid, sigma, _ = window
    gamma = mid * config.skew_bps / (10_000 * config.limit * sigma**2 * 10)
    return ASBaseline(sigma, gamma, 10, config.size, 20.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-partial-fills", action="store_true")
    args = parser.parse_args()
    import hftbacktest as hft
    sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "research"))
    from market_context_study import load_development_frame

    if hft.__version__ != "2.4.4":
        raise ValueError("This comparison uses HftBacktest 2.4.4.")
    protocol = json.loads((Path(__file__).resolve().parents[1] /
                           "reports/submission/holdout_protocol.json").read_text())
    calibration = [to_us(t) for t in protocol["calibration_starts_utc"]]
    testing = [to_us(t) for t in protocol["rehearsal_starts_utc"]]
    starts = calibration + testing
    duration = protocol["development_replay_seconds"] * S
    frame, _, end = load_development_frame(args.study, args.study.parent / "features")
    if starts != sorted(set(starts)) or min(testing) < max(calibration) + duration:
        raise ValueError("Expected distinct chronological calibration and test windows.")
    if starts[-1] + duration + 6 * S >= min(end, to_us(protocol["holdout_start_utc"])):
        raise ValueError("Replay and markouts must remain inside development.")
    predictions = gam_forecasts(frame, starts, duration, protocol)
    print("Causal GAM forecasts prepared", flush=True)
    config = ReplayConfig()
    warm = {t: load_window(hft, args.data, t, t + duration) for t in calibration}
    typical_mid, typical_sigma = np.median([(window[1], window[2]) for window in warm.values()], axis=0)
    target_skew = typical_mid * config.skew_bps / (10_000 * config.limit)
    candidates = {width: glft_from_width(width, target_skew, typical_sigma, config.size)
                  for width in BASE_WIDTHS}
    fitted = []
    for start, window in warm.items():
        baseline = as_quotes(window, config)
        signal = predictions[start]
        neutral = dict.fromkeys(signal, 0.)
        variants = [("as_gam", baseline, signal, False, 0.)]
        variants.extend((f"glft_{w:g}", quotes, signal, True, 0.) for w, quotes in candidates.items())
        variants.extend((f"control_{w:g}", baseline, neutral, False, w)
                        for w in protocol["width_candidates_usdt"])
        fitted.extend(evaluate_window(hft, window, start, duration, variants, not args.no_partial_fills))
        print(f"Calibrated {pd.Timestamp(start, unit='us', tz='UTC')}", flush=True)
    calibration_rows = pd.DataFrame(fitted)
    volume = calibration_rows.groupby(["variant", "queue"])["btc"].sum()
    chosen = min(candidates, key=lambda w: (
        (volume[f"glft_{w:g}"] - volume["as_gam"]).abs().sum(), w))
    matched = {queue: min(protocol["width_candidates_usdt"], key=lambda w: (
        abs(volume[f"control_{w:g}"][queue] - volume[f"glft_{chosen:g}"][queue]), w))
        for queue in QUEUES_MODELS}
    print(f"Calibrated GLFT base width {chosen:g}; neutral AS widening {matched}", flush=True)
    results = []
    for start in testing:
        window = load_window(hft, args.data, start, start + duration)
        baseline, glft = as_quotes(window, config), candidates[chosen]
        signal = predictions[start]
        neutral = dict.fromkeys(signal, 0.)
        variants = [("as_no_signal", baseline, neutral, False, 0.),
                    ("as_gam", baseline, signal, False, 0.),
                    ("glft_no_signal", glft, neutral, True, 0.),
                    ("glft_gam", glft, signal, True, 0.)]
        for width in sorted(set(matched.values()) - {0.}):
            variants.append((f"control_{width:g}", baseline, neutral, False, width))
        for row in evaluate_window(hft, window, start, duration, variants, not args.no_partial_fills):
            if row["variant"].startswith("control_"):
                if row["widening"] != matched[row["queue"]]:
                    continue
                row["variant"] = "as_volume_control"
            results.append(row)
        print(f"Evaluated {pd.Timestamp(start, unit='us', tz='UTC')}", flush=True)
    windows = pd.DataFrame(results)
    if (windows["max_inventory"] > config.limit + 1e-12).any():
        raise RuntimeError("Inventory cap exceeded in the comparison.")
    sums = ["gross_usdt", "fee_usdt", "net_usdt", "btc", "turnover_usdt", "markout_cash", "markout_turnover"]
    groups = windows.groupby(["queue", "variant"])
    summary = groups[sums].sum()
    summary["max_inventory"] = groups["max_inventory"].max()
    summary["markout_5_bps"] = 10_000 * summary["markout_cash"] / summary["markout_turnover"]
    args.out.mkdir(parents=True, exist_ok=True)
    windows.to_csv(args.out / "windows.csv", index=False)
    calibration_rows.to_csv(args.out / "calibration.csv", index=False)
    summary.to_csv(args.out / "summary.csv")
    (args.out / "parameters.json").write_text(json.dumps({
        "glft_width": chosen, "A": candidates[chosen].arrival_rate, "k": candidates[chosen].decay,
        "gamma": GAMMA, "as_volume_control_widening": matched, "partial_fills": not args.no_partial_fills,
    }, indent=2), encoding="utf-8")
    print(summary.round(5).to_string())


if __name__ == "__main__":
    main()
