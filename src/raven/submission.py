"""Reusable forecasting and quote controls for the submission."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from . import io
from .evaluation import return_metrics
from .features import HORIZONS, S, asof


QUEUES = ("s_qi", "p_qi")
THRESHOLDS = {5: (0.5, 1, 2), 30: (1, 2, 4)}
# Quotes are read in blocks of this many seconds: the result does not depend on it,
# only peak memory does (one hour of perpetual quotes needs over 1 GB on the VPS).
FEATURE_BLOCK_S = 600
# Secondary forecast (added 2026-12-05 after the holdout start, before any holdout data was read):
# the finalist inputs plus the demeaned Bybit spot gap, used only where the Bybit quote is fresh.
BYBIT_INPUTS = (*QUEUES, "bybit_gap")
BYBIT_MEAN_S = 1800
# Fewer fresh training seconds than this (one hour): use the finalist everywhere.
MIN_BYBIT_TRAIN = 3600
FINALIST = {5: "gam", 30: "ridge"}


def forecast_models():
    return {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1000)),
        "gam": make_pipeline(
            SplineTransformer(n_knots=5, degree=3, knots="uniform",
                              extrapolation="constant", include_bias=False),
            StandardScaler(), Ridge(alpha=1000),
        ),
    }


def quote_table(data, venue, start, end):
    return io.load(data, venue, "bookTicker", start, end,
                   columns=["bid_px", "ask_px", "bid_qty", "ask_qty"]).to_pandas()


def queue_features(data, start, end):
    """Build the two queue signals and targets on the arrival-time clock."""
    step = FEATURE_BLOCK_S * S
    blocks = (_queue_feature_block(data, left, min(left + step, end), end)
              for left in range(start, end, step))
    return pd.concat(blocks, ignore_index=True)


def _queue_feature_block(data, start, stop, end):
    times = np.arange(start, stop, S)
    frame = pd.DataFrame({"t": times})
    for tag, venue in (("s", "binance_spot"), ("p", "binance_um")):
        read_end = min(end, stop + max(HORIZONS) * S) if tag == "s" else stop
        quotes = quote_table(data, venue, start - 2 * S, read_end)
        received = quotes["ts_local"].to_numpy()
        bid_size = quotes["bid_qty"].to_numpy()
        ask_size = quotes["ask_qty"].to_numpy()
        total_size = bid_size + ask_size
        imbalance = np.divide(bid_size - ask_size, total_size,
                              out=np.full_like(total_size, np.nan, dtype=float), where=total_size > 0)
        frame[f"{tag}_qi"] = asof(received, imbalance, times)
        frame[f"{tag}_age"] = (times - asof(received, received, times)) / S
        if tag == "s":
            mid = ((quotes["bid_px"] + quotes["ask_px"]) / 2).to_numpy()
            current = asof(received, mid, times)
            frame["s_log_mid"] = np.log(current)
            for h in HORIZONS:
                future = times + h * S
                frame[f"y_{h}"] = np.log(asof(received, mid, future) / current) * 1e4
                frame[f"age_{h}"] = (future - asof(received, received, future)) / S
    frame["b_log_mid"], frame["b_age"] = _bybit_mid(data, start, stop, times)
    return frame


def bybit_table(data, start, end):
    """Bybit spot best quotes; empty when the archive has no Bybit data (e.g. the sample)."""
    if data is None or not (Path(data) / "venue=bybit_spot" / "stream=bbo").exists():
        return pd.DataFrame({"ts_local": [], "bid_px": [], "ask_px": []})
    return io.load(data, "bybit_spot", "bbo", start, end, columns=["bid_px", "ask_px"]).to_pandas()


def _bybit_mid(data, start, stop, times):
    """Last Bybit spot log mid received at or before each second, and its age in seconds."""
    quotes = bybit_table(data, start - 2 * S, stop)
    bid, ask = quotes["bid_px"].to_numpy(float), quotes["ask_px"].to_numpy(float)
    keep = (bid > 0) & (ask >= bid) & np.isfinite(ask)
    received = quotes["ts_local"].to_numpy()[keep].astype(np.int64)
    if not len(received):
        return np.full(len(times), np.nan), np.full(len(times), np.inf)
    log_mid = np.log((bid[keep] + ask[keep]) / 2)
    return asof(received, log_mid, times), (times - asof(received, received, times)) / S


def bybit_gap(frame):
    """Bybit minus Binance spot log mid in bp, less its mean over the previous 30 minutes.

    NaN when either quote is older than 2 s; the mean needs 15 minutes of fresh seconds.
    """
    if "b_age" not in frame:
        return pd.Series(np.nan, index=frame.index)
    fresh = frame["s_age"].le(2) & frame["b_age"].le(2)
    gap = (1e4 * (frame["b_log_mid"] - frame["s_log_mid"])).where(fresh)
    return gap - gap.shift().rolling(BYBIT_MEAN_S, min_periods=BYBIT_MEAN_S // 2).mean()


def forecast(data, start, split, end, *, lookback, refit, lead):
    """Fit on mature labels and predict chronologically, with a fixed deployment lead."""
    if not start < split < end or min(lookback, refit) <= 0 or lead < 0:
        raise ValueError("Invalid timeline, training length or refit parameters.")
    frame = queue_features(data, start, end)
    times = frame["t"].to_numpy()
    frame["bybit_gap"] = bybit_gap(frame)
    inputs = frame.loc[:, list(QUEUES)]
    ready = inputs.notna().all(axis=1) & frame["s_age"].le(2) & frame["p_age"].le(2)
    bybit_inputs = frame.loc[:, list(BYBIT_INPUTS)]
    bybit_ready = (ready & frame["bybit_gap"].notna()).to_numpy()
    all_predictions, scores = [], []
    for horizon in HORIZONS:
        target = frame[f"y_{horizon}"].to_numpy()
        future = times + horizon * S
        valid_label = np.isfinite(target) & frame[f"age_{horizon}"].le(2).to_numpy()
        test_grid = (times >= split) & (future < end)
        horizon_predictions = []
        for activation in range(split, end, refit * S):
            cutoff = activation - lead * S
            train = ready & valid_label & (times >= cutoff - lookback * S) & (future < cutoff)
            test = ready & test_grid & (times >= activation) & (times < activation + refit * S)
            if not test.any():
                continue
            if train.sum() < 2:
                raise ValueError(f"Insufficient training data for the {horizon}s target.")
            out = pd.DataFrame({
                "t": times[test], "horizon_s": horizon, "actual_bps": target[test],
                "label_valid": valid_label[test], "activation_us": activation,
                "last_train_label_us": int(future[train].max()),
            })
            out["zero"] = 0.0
            for name, model in forecast_models().items():
                out[name] = model.fit(inputs.loc[train], target[train]).predict(inputs.loc[test])
            # Bybit model: trained on seconds with a fresh Bybit quote; where the quote is
            # missing or older than 2 s it falls back to the finalist for that horizon.
            fresh = bybit_ready[test]
            out["bybit_fresh"] = fresh
            out["bybit"] = out[FINALIST[horizon]]
            bybit_train = train & bybit_ready
            if bybit_train.sum() >= MIN_BYBIT_TRAIN and fresh.any():
                fit = bybit_inputs.loc[bybit_train].copy()
                live = bybit_inputs.loc[test].loc[fresh].copy()
                # Clip the gap at its training 0.5% and 99.5% quantiles, as in the development study.
                low, high = fit["bybit_gap"].quantile([.005, .995])
                fit["bybit_gap"], live["bybit_gap"] = fit["bybit_gap"].clip(low, high), live["bybit_gap"].clip(low, high)
                model = forecast_models()[FINALIST[horizon]].fit(fit, target[bybit_train])
                out.loc[fresh, "bybit"] = model.predict(live)
            horizon_predictions.append(out)
        if not horizon_predictions:
            raise ValueError(f"No usable forecast inputs for the {horizon}s target.")
        predictions = pd.concat(horizon_predictions, ignore_index=True)
        all_predictions.append(predictions)
        evaluation = predictions.loc[predictions["label_valid"]]
        if evaluation.empty:
            raise ValueError(f"No valid test labels for the {horizon}s target.")
        grid_rows = int(test_grid.sum())
        for name in ("zero", "ridge", "gam", "bybit"):
            scores.append({
                "horizon_s": horizon, "model": name, "rows": len(evaluation),
                "grid_rows": grid_rows, "prediction_rows": len(predictions),
                "prediction_coverage": len(predictions) / grid_rows,
                "evaluation_coverage": len(evaluation) / grid_rows,
                **return_metrics(evaluation["actual_bps"].to_numpy(),
                                 evaluation[name].to_numpy(), THRESHOLDS[horizon]),
            })
    return pd.concat(all_predictions, ignore_index=True), pd.DataFrame(scores)


def protect_exposed_side(bid, ask, drift, threshold):
    if drift > threshold:
        return bid, ask + drift
    if drift < -threshold:
        return bid + drift, ask
    return bid, ask
