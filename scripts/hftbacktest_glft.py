"""Offline GLFT and HftBacktest queue experiment on recorded Binance Spot."""

import argparse
from math import ceil, floor, isfinite, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from raven.book import build_book
from raven.glft import GLFTQuotes
from raven.io import load, to_us
from raven.queue_priority import retention_blockers
from raven.replay import ReplayConfig


SECOND = 1_000_000_000
LEVELS = 10


def event_feed(hft, book, trades):
    """Convert 10 reconstructed levels into changes on a single receipt-time clock."""
    events = []
    previous = ({}, {})
    sides = (hft.BUY_EVENT, hft.SELL_EVENT)
    depths = [
        book[[f"{name}_{level}" for level in range(1, LEVELS + 1)]].to_numpy()
        for name in ("bid_px", "bid_qty", "ask_px", "ask_qty")
    ]
    for i, time in enumerate(book["ts_local"].to_numpy()):
        stamp = int(time) * 1000
        for j, side in enumerate(sides):
            prices, quantities = depths[2 * j:2 * j + 2]
            levels = {p: q for p, q in zip(prices[i], quantities[i]) if np.isfinite(p)}
            for price in previous[j].keys() - levels.keys():
                events.append((hft.DEPTH_EVENT | side, stamp, stamp, price, 0., 0, 0, 0.))
            for price, qty in levels.items():
                if previous[j].get(price) != qty:
                    events.append((hft.DEPTH_EVENT | side, stamp, stamp, price, qty, 0, 0, 0.))
            previous[j].clear()
            previous[j].update(levels)
    for row in trades.itertuples(index=False):
        stamp = int(row.ts_local) * 1000
        side = hft.SELL_EVENT if row.is_buyer_maker else hft.BUY_EVENT
        events.append((hft.TRADE_EVENT | side, stamp, stamp, row.price, row.qty, 0, 0, 0.))
    data = np.array(events, dtype=hft.event_dtype)
    # Match the Raven replay tie rule: trades precede depth at the same timestamp.
    order = np.lexsort(((data["ev"] & 0xFF) == hft.DEPTH_EVENT, data["local_ts"]))
    data = data[order]
    data["ev"] |= hft.LOCAL_EVENT | hft.EXCH_EVENT
    return data


def run(hft, events, start, end, quotes, queue, forecasts, dynamic, protection, inventory_penalty,
        *, widening=0.0, markout_mids=None, partial_fills=True, queue_priority=None, priority_counts=None,
        side_widening=None, protection_width=None, protection_threshold=.75, protection_mode="step",
        rule_needs_forecast=False, perp=None, perp_rule=None, step_ns=SECOND, latency_ns=None):
    """Replay one window; quotes are revised every step_ns (default one second).

    Options added 2026-12-06 (all off by default): side_widening {second_us: (bid, ask)} extra
    USDT; protection_mode "linear" scales the imbalance widening from 0 at protection_threshold
    to protection_width at |imbalance| = 1; rule_needs_forecast applies a side's widening only
    when the forecast points the same way (bid: forecast < 0, ask: > 0); perp = (times_ns,
    mids) with perp_rule = (lookback_ns, threshold_bps, width) widens the side a recent perp
    move points at; latency_ns = (entry, response) replaces the configured order latency.
    Volatility and markout keep their per-second clock whatever step_ns is.
    """
    cfg = ReplayConfig()
    if SECOND % step_ns:
        raise ValueError("step_ns must divide one second.")
    entry_ns, response_ns = latency_ns or (cfg.insert_ms * 1_000_000, cfg.cancel_ms * 1_000_000)
    if perp is not None:
        perp_times, perp_mids = perp
    # Configure the lot increment separately from the order size.
    asset = (hft.BacktestAsset().data(events).linear_asset(1).tick_size(cfg.tick)
             .lot_size(0.00001).constant_order_latency(int(entry_ns), int(response_ns))
             .trading_value_fee_model(cfg.fee_bps / 10_000, cfg.fee_bps / 10_000))
    if partial_fills:
        asset.partial_fill_exchange()
    else:
        asset.no_partial_fill_exchange()
    if queue == "prudent":
        asset.risk_adverse_queue_model()
    else:
        asset.power_prob_queue_model(2.0)
    bt = hft.HashMapMarketDepthBacktest([asset])
    tick = cfg.tick
    order_ids = [0, 0]
    entry_times = [0, 0]
    next_id = 1
    cancellations = kept_decisions = 0
    prev_mid = variance = frozen_sigma = np.nan
    mid = np.nan
    max_inventory = 0.0
    last_cash = last_position = last_turnover = markout_cash = markout_turnover = 0.0
    try:
        if bt.elapse(1):
            raise ValueError("Empty HftBacktest replay.")
        time = ((bt.current_timestamp // SECOND) + 1) * SECOND
        while time <= end:
            status = bt.elapse(time - bt.current_timestamp)
            if status:
                raise ValueError(f"HftBacktest elapse returned {status} at {time}; feed ends at "
                                 f"{events['local_ts'][-1]}, queue={queue}, widening={widening}.")
            depth = bt.depth(0)
            bid, ask = depth.best_bid, depth.best_ask
            if not (isfinite(bid) and isfinite(ask) and 0 < bid < ask):
                if time >= start:
                    raise ValueError(f"Invalid order book at {time}.")
                time += step_ns
                continue
            mid = (bid + ask) / 2
            on_second = time % SECOND == 0
            if on_second and isfinite(prev_mid):
                change = (mid - prev_mid)**2
                variance = change if not isfinite(variance) else .99 * variance + .01 * change
            if on_second:
                prev_mid = mid
            inventory = bt.position(0)
            max_inventory = max(max_inventory, abs(inventory))
            if markout_mids is not None and time > start and on_second:
                state = bt.state_values(0)
                cash, turnover = state.balance, state.trading_value
                future_mid = markout_mids.get(time)
                if future_mid is not None:
                    markout_cash += cash - last_cash + (inventory - last_position) * future_mid
                    markout_turnover += turnover - last_turnover
                last_cash, last_position, last_turnover = cash, inventory, turnover
            if time == end:
                break
            if time < start or not isfinite(variance):
                time += step_ns
                continue
            if not isfinite(frozen_sigma):
                frozen_sigma = sqrt(variance)
            sigma = sqrt(variance) if dynamic else frozen_sigma
            second_us = time // SECOND * SECOND // 1000
            forecast = forecasts.get(second_us, 0.0 if not forecasts else np.nan)
            # Which sides a rule may widen: both, or only the one the forecast points against.
            bid_ok = not rule_needs_forecast or forecast < 0
            ask_ok = not rule_needs_forecast or forecast > 0
            bid_qty = depth.bid_qty_at_tick(depth.best_bid_tick)
            ask_qty = depth.ask_qty_at_tick(depth.best_ask_tick)
            imbalance = (bid_qty - ask_qty) / (bid_qty + ask_qty) if bid_qty + ask_qty > 0 else 0
            bid_target, ask_target = quotes.prices(mid, inventory, sigma,
                                                   mid * cfg.signal_multiplier * forecast / 10_000,
                                                   inventory_penalty)
            bid_target -= widening
            ask_target += widening
            if side_widening is not None:
                # Extra USDT per side for this second, e.g. after a burst of aggressive orders.
                extra_bid, extra_ask = side_widening.get(second_us, (0.0, 0.0))
                bid_target -= extra_bid if bid_ok else 0
                ask_target += extra_ask if ask_ok else 0
            if protection:
                # Widen only the side exposed to the direction of the queue imbalance.
                # Default: one tick when |imbalance| >= 0.75; width and threshold can be set.
                width = tick if protection_width is None else protection_width
                if protection_mode == "linear":
                    width *= min(1.0, max(0.0, (abs(imbalance) - protection_threshold) / (1 - protection_threshold)))
                    bid_target -= width if imbalance < 0 and bid_ok else 0
                    ask_target += width if imbalance > 0 and ask_ok else 0
                else:
                    bid_target -= width if imbalance <= -protection_threshold and bid_ok else 0
                    ask_target += width if imbalance >= protection_threshold and ask_ok else 0
            if perp_rule is not None:
                # Recent perp move (as received by now): widen the spot side it points at.
                lookback, threshold, width = perp_rule
                now = np.searchsorted(perp_times, time, side="right") - 1
                then = np.searchsorted(perp_times, time - lookback, side="right") - 1
                if now >= 0 and then >= 0:
                    move = 1e4 * (perp_mids[now] / perp_mids[then] - 1)
                    bid_target -= width if move <= -threshold and bid_ok else 0
                    ask_target += width if move >= threshold and ask_ok else 0
            targets = (min(floor(bid_target / tick + 1e-8), depth.best_bid_tick),
                       max(ceil(ask_target / tick - 1e-8), depth.best_ask_tick)) if isfinite(forecast) else (None, None)
            bt.clear_inactive_orders(0)
            orders = bt.orders(0)
            for side, target in enumerate(targets):
                direction = 1 if side == 0 else -1
                allowed = direction * inventory + cfg.size <= cfg.limit + 1e-12
                order = orders.get(order_ids[side]) if order_ids[side] else None
                if order is not None:
                    if order.cancellable and (not allowed or order.price_tick != target):
                        best = depth.best_bid_tick if side == 0 else depth.best_ask_tick
                        if queue_priority is not None:
                            blockers = retention_blockers(
                                current=order.price_tick, target=target, best=best, allowed=allowed,
                                direction=direction, forecast=forecast, size=cfg.size,
                                ahead=queue_priority.ahead(side == 0, order.price_tick, entry_times[side], time),
                            )
                            if priority_counts is not None:
                                priority_counts[blockers] += 1
                            if not blockers:
                                kept_decisions += 1
                                continue
                        bt.cancel(0, order_ids[side], False)
                        cancellations += 1
                elif allowed and target is not None and target > 0:
                    submit = bt.submit_buy_order if side == 0 else bt.submit_sell_order
                    submit(0, next_id, target * tick, cfg.size, hft.GTX, hft.LIMIT, False)
                    order_ids[side] = next_id
                    entry_times[side] = time + entry_ns
                    next_id += 1
            time += step_ns
        state = bt.state_values(0)
        gross = state.balance + state.position * mid
        return {"queue": queue, "dynamic_volatility": dynamic, "protection": protection,
                "inventory_penalty": inventory_penalty, "max_inventory": max_inventory,
                "orders_submitted": next_id - 1, "trades": state.num_trades,
                "cancel_requests": cancellations, "kept_decisions": kept_decisions,
                "btc": state.trading_volume, "inventory": state.position,
                "gross_usdt": gross, "fee_usdt": state.fee, "net_usdt": gross - state.fee,
                "turnover_usdt": state.trading_value, "markout_cash": markout_cash,
                "markout_turnover": markout_turnover,
                "markout_5_bps": 10_000 * markout_cash / markout_turnover if markout_turnover else np.nan}
    finally:
        bt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("sample_data"))
    parser.add_argument("--start", default="2026-12-01T14:49:30Z")
    parser.add_argument("--end", default="2026-12-01T14:50:59Z")
    parser.add_argument("--arrival-rate", type=float, required=True, help="Scenario A, arrivals per second.")
    parser.add_argument("--decay", type=float, required=True, help="Scenario k, inverse price distance.")
    parser.add_argument("--gamma", type=float, required=True)
    parser.add_argument("--inventory-penalty", type=float, default=0.0,
                        help="Also test an ongoing quadratic cost in USDT per BTC squared per second.")
    parser.add_argument("--forecast", type=Path, help="Optional aligned 5 s forecast Parquet.")
    parser.add_argument("--forecast-column", default="gam")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    import hftbacktest as hft

    cfg = ReplayConfig()
    quotes = GLFTQuotes(args.arrival_rate, args.decay, args.gamma, cfg.size)
    start, end = to_us(args.start), to_us(args.end)
    if end <= start or start % 1_000_000 or end % 1_000_000:
        parser.error("Use increasing, whole-second start and end times.")
    if not isfinite(args.inventory_penalty) or args.inventory_penalty < 0:
        parser.error("--inventory-penalty must be finite and nonnegative.")
    stop = end + 1_000_000
    book, _ = build_book(args.data, "binance_spot", start - 600_000_000, stop)
    valid = np.flatnonzero(book["book_valid"].to_numpy())
    if not valid.size or book["ts_local"].iloc[valid[0]] >= start:
        raise ValueError("No valid warmup book before the replay.")
    book = book.iloc[valid[0]:]
    if not book["book_valid"].all():
        raise ValueError("Sequence gap in replay input. Choose a continuous book window.")
    trades = load(args.data, "binance_spot", "aggTrade", int(book["ts_local"].iat[0]), stop,
                  columns=["price", "qty", "is_buyer_maker"]).to_pandas()
    feed = event_feed(hft, book, trades)
    forecasts = {}
    if args.forecast:
        values = pd.read_parquet(args.forecast).query("horizon_s == 5").set_index("t")[args.forecast_column]
        if not values.index.is_unique or not values.loc[(values.index >= start) & (values.index < end)].notna().any():
            raise ValueError("Expected unique, aligned 5 s forecasts in the replay interval.")
        forecasts = values.to_dict()
    modes = [(False, False, 0.), (True, False, 0.), (True, True, 0.)]
    if args.inventory_penalty:
        modes.append((True, True, args.inventory_penalty))
    result = pd.DataFrame(run(hft, feed, start * 1000, end * 1000, quotes, queue,
                              forecasts, dynamic, protection, penalty)
                          for queue in ("prudent", "probabilistic") for dynamic, protection, penalty in modes)
    print(result.to_string(index=False))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
