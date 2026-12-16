"""Is a forecast really better than another one? Diebold-Mariano with HAC errors + FDR.

Diebold & Mariano (1995): d_t = e_A(t)^2 - e_B(t)^2 is the per-second loss difference.
If B is no better than A, mean(d) = 0. The t statistic uses a Newey-West (Bartlett)
long-run variance, because d_t is autocorrelated: labels of nearby seconds overlap
(a 30 s target shares 29 s with the next one) and volatility comes in clusters.

Several variants tested at once: Benjamini-Hochberg keeps the expected share of false
discoveries among the "significant" ones below q.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def newey_west_var(d: np.ndarray, lags: int) -> float:
    """Long-run variance of the mean of d (Bartlett kernel)."""
    d = np.asarray(d, float) - np.mean(d)
    n = len(d)
    v = d @ d / n
    for k in range(1, min(lags, n - 1) + 1):
        v += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n
    return v / n


def diebold_mariano(y, pred_a, pred_b, lags: int) -> dict:
    """B against A. t > 0 means B has the smaller squared error. p is one-sided."""
    y, a, b = (np.asarray(v, float) for v in (y, pred_a, pred_b))
    d = (y - a) ** 2 - (y - b) ** 2
    se = np.sqrt(newey_west_var(d, lags))
    t = d.mean() / se if se > 0 else np.nan
    return {"dm_t": t, "dm_p": 1 - norm.cdf(t) if np.isfinite(t) else np.nan}


def benjamini_hochberg(p) -> np.ndarray:
    """Adjusted p-values (q-values); NaN stays NaN."""
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / np.arange(1, len(pv) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(len(pv))
    adj[order] = np.minimum(ranked, 1)
    out[ok] = adj
    return out
