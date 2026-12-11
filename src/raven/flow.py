"""Causal buy/sell counts and a discrete-time, linear Hawkes-style intensity."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter

from .features import S, window_sum


def trade_counts(trades, grid: np.ndarray) -> np.ndarray:
    ts = trades["ts_local"].to_numpy()
    sell = trades["is_buyer_maker"].to_numpy().astype(float)
    return np.column_stack((window_sum(ts, 1 - sell, grid, 1), window_sum(ts, sell, grid, 1)))


def exponential_counts(counts: np.ndarray, tau_s: float) -> np.ndarray:
    decay = np.exp(-1 / tau_s)
    return lfilter([1 - decay], [1, -decay], counts, axis=0)


def imbalance(rates: np.ndarray) -> np.ndarray:
    total = rates.sum(axis=1)
    return np.divide(rates[:, 0] - rates[:, 1], total, out=np.zeros_like(total), where=total > 0)


def fit_intensity(history: np.ndarray, next_counts: np.ndarray) -> np.ndarray:
    """Fit one nonnegative linear Poisson intensity per side on eligible training pairs.

    The exponential history is normalized. Row sums below one enforce a sufficient
    stability condition for the two-channel discrete-time excitation system.
    """
    x = np.column_stack((np.ones(len(history)), history))
    weights = []
    for y in next_counts.T:
        def loss(w):
            rates = x @ w
            return np.mean(rates - y * np.log(rates)), x.T @ (1 - y / rates) / len(rates)

        result = minimize(
            loss, [max(float(y.mean()), 0.001), 0.0, 0.0], jac=True, method="SLSQP",
            bounds=[(0.0001, None), (0, None), (0, None)],
            constraints=[{"type": "ineq", "fun": lambda w: 0.98 - w[1:].sum()}],
            options={"ftol": 1e-9, "maxiter": 300},
        )
        if not result.success:
            raise RuntimeError(f"Intensity fit failed: {result.message}")
        weights.append(result.x)
    return np.asarray(weights)


def walk_forward(df, counts: np.ndarray, alpha: float = 10.0):
    """Predict all variants on a shared grid, with training strictly before each fold."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from .features import HORIZONS

    n = len(df)
    edges = np.linspace(n * 0.6, n - max(HORIZONS), 5, dtype=int)
    times = df["t"].to_numpy()
    book = df[["s_qi", "p_qi"]].to_numpy()
    actual = df[[f"y_{h}" for h in HORIZONS]].to_numpy()
    eligible = df["book_ok"].to_numpy() & np.isfinite(np.column_stack((book, actual))).all(axis=1)
    # One shared, fixed decay for both flow variants isolates the fitted excitation.
    history = exponential_counts(counts, 10.0)
    ema = imbalance(history)
    predictions = {
        h: {name: np.full(n, np.nan) for name in ("queue", "ema", "hawkes")}
        for h in HORIZONS
    }
    fold = np.full(n, -1, dtype=int)
    for i, (start, end) in enumerate(zip(edges, edges[1:])):
        fold[start:end] = i
        # A pair at index j uses the trade count at j+1 as its label.
        weights = fit_intensity(history[60:start - 1], counts[61:start])
        rates = weights[:, 0] + history @ weights[:, 1:].T
        models = {"queue": book, "ema": np.column_stack((book, ema)),
                  "hawkes": np.column_stack((book, imbalance(rates)))}
        test = np.flatnonzero(eligible[start:end]) + start
        for col, h in enumerate(HORIZONS):
            train = eligible & (times + h * S < times[start])
            train[:60] = False
            for name, x in models.items():
                ridge = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
                ridge.fit(x[train], actual[train, col])
                predictions[h][name][test] = ridge.predict(x[test])
    return predictions, fold
