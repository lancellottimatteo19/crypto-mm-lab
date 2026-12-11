"""Fit an exponential full-fill rate from passive Spot quote probes."""
from __future__ import annotations

from dataclasses import dataclass
from math import log1p

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

def fit_fill_curve(rows):
    """Profiled exponential survival likelihood with right-censored exposures."""
    distance, seconds, filled = rows.T
    n = filled.sum()
    if n == 0 or np.ptp(distance) == 0:
        raise ValueError("Fill curve requires fills and multiple quote distances")

    def profile(k):
        log_a = np.log(n) - logsumexp(np.log(seconds) - k * distance)
        return n - n * log_a + k * (distance @ filled), log_a

    result = minimize_scalar(lambda x: profile(x)[0], bounds=(0, 20), method="bounded")
    if not result.success:
        raise RuntimeError(f"Fill calibration failed: {result.message}")
    k = result.x if result.fun < profile(0)[0] else 0.0
    return float(np.exp(profile(k)[1])), float(k)


def fill_score(rows, baseline, a, k):
    distance, seconds, filled = rows.T
    log_rate = np.log(a) - k * distance
    expected = seconds @ np.exp(log_rate)
    nll = expected - filled @ log_rate
    constant_nll = seconds.sum() * baseline - filled.sum() * np.log(baseline)
    return float((constant_nll - nll) / len(rows)), float(expected)


def distance_table(train, validation):
    """Report empirical exposure and fill rates at the initial quote distance."""
    lines = ["", "Proportional queue, observed full fills and exposure by initial distance.", "",
             "| Distance USDT/BTC | Train fills | Train seconds | Train fills/s | "
             "Validation fills | Validation seconds | Validation fills/s |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    edges = (0, 0.1, 0.5, 1, 2, np.inf)
    for lo, hi in zip(edges, edges[1:]):
        columns = []
        for rows in (train, validation):
            distance, seconds, filled = rows.T
            mask = (distance >= lo) & (distance < hi)
            n, exposure = filled[mask].sum(), seconds[mask].sum()
            rate = f"{n / exposure:.4f}" if exposure else "—"
            columns.extend((f"{n:.0f}", f"{exposure:.1f}", rate))
        lines.append(f"| [{lo:g}, {hi:g}) | " + " | ".join(columns) + " |")
    return lines


@dataclass(frozen=True)
class ASQuotes:
    """Effective-horizon AS heuristic in USDT/BTC, with trade size in BTC."""

    sigma: float
    gamma: float
    horizon_s: float
    size: float
    k: float

    @property
    def half_spread(self):
        risk = self.gamma * self.size
        return risk * self.sigma**2 * self.horizon_s / 2 + log1p(risk / self.k) / risk

    def __call__(self, mid, inventory, signal_shift):
        center = mid - self.gamma * self.sigma**2 * self.horizon_s * inventory + signal_shift
        width = self.half_spread
        return center - width, center + width
