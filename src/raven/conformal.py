"""Conformal prediction intervals for a point forecast, on a time-ordered 1 s grid.

All three methods use the absolute error |y - y_hat| as score and give a symmetric
interval y_hat ± q_t. The error of the forecast made at time t is only known at
t + horizon, so every method below uses only scores whose label had arrived by t.

    static_quantile   split conformal: one q from a calibration set, never updated
    rolling_quantile  q_t = conformal quantile of the scores known in the last `window_s`
    aci_quantiles     adaptive conformal inference (Gibbs and Candes, 2021): the target
                      miscoverage alpha_t moves after every known error,
                      alpha_{t+1} = alpha_t + gamma * (alpha - err_t),
                      and q_t is the (1 - alpha_t) quantile of the calibration scores
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def conformal_level(n: int, alpha: float) -> float:
    """Finite-sample quantile level ceil((n + 1)(1 - alpha)) / n, capped at 1."""
    return min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)


def static_quantile(cal_scores: np.ndarray, alpha: float) -> float:
    cal = np.asarray(cal_scores, dtype=float)
    return float(np.quantile(cal, conformal_level(len(cal), alpha), method="higher"))


def rolling_quantile(t_us: np.ndarray, scores: np.ndarray, horizon_s: float, alpha: float,
                     window_s: float, min_points: int = 300) -> np.ndarray:
    """q at each t from the scores whose label time (t_i + horizon) lies in (t - window, t].

    Returns NaN where fewer than min_points scores are known (the caller falls back).
    """
    known_at = pd.to_datetime(np.asarray(t_us) + int(horizon_s * 1e6), unit="us")
    s = pd.Series(np.asarray(scores, dtype=float), index=known_at)
    level = 1 - alpha  # with n >= 300 the finite-sample correction is below 0.4 %
    q = s.rolling(f"{int(window_s)}s").quantile(level, interpolation="higher")
    n = s.rolling(f"{int(window_s)}s").count()
    q[n < min_points] = np.nan
    known = pd.DataFrame({"known_at": known_at, "q": q.to_numpy()})
    known = known.groupby("known_at", as_index=False).last()  # one value per arrival time
    query = pd.DataFrame({"t": pd.to_datetime(np.asarray(t_us), unit="us")})
    out = pd.merge_asof(query, known, left_on="t", right_on="known_at", direction="backward")
    return out["q"].to_numpy()


def aci_quantiles(t_us: np.ndarray, scores: np.ndarray, cal_scores: np.ndarray,
                  horizon_s: float, alpha: float, gamma: float) -> tuple[np.ndarray, np.ndarray]:
    """Adaptive conformal inference with delayed feedback.

    Returns (q_t, alpha_t). alpha_t <= 0 gives an infinite interval, >= 1 an empty one.
    """
    t = np.asarray(t_us, dtype=np.int64)
    scores = np.asarray(scores, dtype=float)
    cal = np.sort(np.asarray(cal_scores, dtype=float))
    n = len(cal)
    delay = int(horizon_s * 1e6)
    q = np.empty(len(t))
    a = np.empty(len(t))
    alpha_t = alpha
    j = 0  # next forecast whose error is not yet known
    for i in range(len(t)):
        while j < i and t[j] + delay <= t[i]:
            err = scores[j] > q[j]
            alpha_t += gamma * (alpha - err)
            j += 1
        a[i] = alpha_t
        if alpha_t <= 0:
            q[i] = np.inf
        elif alpha_t >= 1:
            q[i] = 0.0
        else:
            k = min(n - 1, math.ceil((n + 1) * (1 - alpha_t)) - 1)
            q[i] = cal[max(k, 0)]
    return q, a
