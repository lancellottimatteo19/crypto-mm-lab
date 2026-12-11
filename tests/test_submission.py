import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from raven import submission  # noqa: E402
from raven.evaluation import return_metrics  # noqa: E402
from raven.features import S  # noqa: E402


def test_queue_features_use_local_arrival_not_exchange_time(monkeypatch):
    spot = pd.DataFrame({
        "ts_local": [S, 5 * S, 6 * S],
        "bid_px": [99.0, 100.0, 101.0], "ask_px": [101.0, 102.0, 103.0],
        "bid_qty": [3.0, 3.0, 3.0], "ask_qty": [1.0, 1.0, 1.0],
    })
    perp = pd.DataFrame({
        "ts_local": [S, 2 * S + 80_000], "ts_exchange": [S, 2 * S - 50_000],
        "bid_qty": [1.0, 3.0], "ask_qty": [3.0, 1.0],
    })
    quotes = {"binance_spot": spot, "binance_um": perp}
    monkeypatch.setattr(submission, "quote_table", lambda data, venue, start, end: quotes[venue])

    rows = submission.queue_features(None, S, 7 * S).set_index("t")
    assert rows.loc[2 * S, "p_qi"] == -0.5
    assert rows.loc[2 * S, "p_age"] == 1.0
    assert rows.loc[3 * S, "p_qi"] == 0.5
    assert rows.loc[S, "y_5"] == pytest.approx(1e4 * np.log(102 / 100))


def test_forecast_uses_mature_labels_and_reports_shared_coverage(monkeypatch):
    seconds = np.arange(120)
    frame = pd.DataFrame({"t": seconds * S, "s_qi": np.sin(seconds), "p_qi": np.cos(seconds),
                          "s_age": 0.0, "p_age": 0.0})
    for horizon in (5, 30):
        frame[f"y_{horizon}"] = np.sin(seconds + horizon)
        frame[f"age_{horizon}"] = 0.0
    frame.loc[62, "p_age"] = 2.1
    frame.loc[63, "age_5"] = 2.1
    monkeypatch.setattr(submission, "queue_features", lambda *args: frame)
    kwargs = dict(lookback=60, refit=20, lead=3)
    predictions, scores = submission.forecast(None, 0, 60 * S, 120 * S, **kwargs)

    assert (predictions["last_train_label_us"] == predictions["activation_us"] - 4 * S).all()
    assert 62 * S not in predictions["t"].values
    rows_5s = scores.query("horizon_s == 5")
    assert (rows_5s["grid_rows"] == 55).all()
    assert (rows_5s["prediction_rows"] == 54).all()
    assert (rows_5s["rows"] == 53).all()
    assert rows_5s["evaluation_coverage"].to_numpy() == pytest.approx([53 / 55] * 4)

    # Labels ending exactly at the first fit cutoff must not influence the fitted model.
    frame.loc[57 - 5, "y_5"] = 1000.0
    frame.loc[57 - 30, "y_30"] = 1000.0
    changed, _ = submission.forecast(None, 0, 60 * S, 120 * S, **kwargs)
    first_window = predictions["activation_us"] == 60 * S
    pd.testing.assert_frame_equal(predictions.loc[first_window, ["ridge", "gam"]],
                                  changed.loc[first_window, ["ridge", "gam"]])


def test_r2_is_measured_against_zero_even_with_nonzero_mean():
    actual = np.array([1.0, 2.0, 3.0])
    assert return_metrics(actual, np.zeros(3), ())["r2_zero"] == 0.0
    assert return_metrics(actual, actual + 1, ())["r2_zero"] == pytest.approx(1 - 3 / 14)
    assert return_metrics(actual, -actual, ())["r2_zero"] == -3.0


def test_queue_features_keep_quotes_and_future_labels_across_hour_boundary(monkeypatch):
    hour = 3600 * S
    quotes = pd.DataFrame({
        "ts_local": [hour - 2 * S, hour + 3 * S],
        "bid_px": [99.0, 100.0], "ask_px": [101.0, 102.0],
        "bid_qty": [3.0, 1.0], "ask_qty": [1.0, 3.0],
    })

    def bounded_quotes(data, venue, start, end):
        return quotes.loc[quotes["ts_local"].ge(start) & quotes["ts_local"].lt(end)]

    monkeypatch.setattr(submission, "quote_table", bounded_quotes)
    rows = submission.queue_features(None, 0, hour + 8 * S).set_index("t")
    assert rows.at[hour, "p_age"] == 2.0
    assert rows.at[hour, "p_qi"] == 0.5
    assert rows.at[hour - S, "y_5"] == pytest.approx(1e4 * np.log(101 / 100))


def test_three_action_quotes_leave_the_other_side_and_neutral_band_unchanged():
    rule = submission.protect_exposed_side
    assert rule(99.0, 101.0, 0.6, 0.5) == (99.0, 101.6)
    assert rule(99.0, 101.0, -0.6, 0.5) == (98.4, 101.0)
    for drift in (-0.5, 0.0, 0.5):
        assert rule(99.0, 101.0, drift, 0.5) == (99.0, 101.0)


def test_bybit_forecast_falls_back_to_finalist_without_a_fresh_quote(monkeypatch):
    monkeypatch.setattr(submission, "BYBIT_MEAN_S", 20)
    monkeypatch.setattr(submission, "MIN_BYBIT_TRAIN", 10)
    seconds = np.arange(200)
    frame = pd.DataFrame({"t": seconds * S, "s_qi": np.sin(seconds), "p_qi": np.cos(seconds),
                          "s_age": 0.0, "p_age": 0.0, "s_log_mid": 0.0,
                          "b_log_mid": 1e-4 * np.sin(seconds / 3), "b_age": 0.0})
    for horizon in (5, 30):
        frame[f"y_{horizon}"] = np.sin(seconds / 3 + horizon)
        frame[f"age_{horizon}"] = 0.0
    frame.loc[150:, "b_age"] = 2.5
    monkeypatch.setattr(submission, "queue_features", lambda *args: frame)
    predictions, _ = submission.forecast(None, 0, 100 * S, 200 * S, lookback=90, refit=50, lead=3)
    stale = predictions["t"].ge(150 * S)
    for horizon, finalist in submission.FINALIST.items():
        rows = predictions.loc[predictions["horizon_s"].eq(horizon)]
        old, new = rows.loc[stale.loc[rows.index]], rows.loc[~stale.loc[rows.index]]
        assert not old["bybit_fresh"].any() and new["bybit_fresh"].all()
        assert (old["bybit"] == old[finalist]).all()
        assert not np.allclose(new["bybit"], new[finalist])


def test_bybit_gap_uses_only_earlier_seconds_for_its_mean(monkeypatch):
    monkeypatch.setattr(submission, "BYBIT_MEAN_S", 4)
    frame = pd.DataFrame({"s_age": 0.0, "b_age": 0.0, "s_log_mid": 0.0,
                          "b_log_mid": 1e-4 * np.array([1., 1, 1, 1, 9, 1])})
    gap = submission.bybit_gap(frame)
    assert gap.iloc[4] == pytest.approx(8.0)
    frame.loc[5, "b_age"] = 3.0
    assert np.isnan(submission.bybit_gap(frame).iloc[5])
