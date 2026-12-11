"""Causal exponential Hawkes state and fixed-decay likelihood."""

from dataclasses import dataclass
from math import exp

import numpy as np
from numba import njit
from scipy.optimize import minimize


@njit
def history_before(times, counts, decay):
    """Unnormalised excitation before each batch of simultaneous events."""
    history = np.zeros(len(times))
    for i in range(1, len(times)):
        history[i] = (history[i - 1] + counts[i - 1]) * exp(-decay * (times[i] - times[i - 1]))
    return history


@njit
def objective(parameters, excitation, counts, elapsed, exposure):
    base, branching = parameters
    score = base * elapsed + branching * exposure
    base_gradient, branching_gradient = elapsed, exposure
    for state, count in zip(excitation, counts):
        intensity = base + branching * state
        score -= count * np.log(intensity)
        ratio = count / intensity
        base_gradient -= ratio
        branching_gradient -= ratio * state
    return score, np.array([base_gradient, branching_gradient])


@dataclass(frozen=True)
class ArrivalWindow:
    excitation: np.ndarray
    counts: np.ndarray
    elapsed: float
    exposure: float

    def log_likelihood(self, base: float, branching: float) -> float:
        return -objective(np.array([base, branching]), self.excitation, self.counts,
                          self.elapsed, self.exposure)[0]

    def fit(self) -> tuple[float, float]:
        mean = self.counts.sum() / self.elapsed
        if mean <= 0:
            raise ValueError("Hawkes calibration needs observed trades.")
        initial = np.array([.5 * mean, .5])
        fit = minimize(objective, initial, jac=True, method="L-BFGS-B",
                       bounds=[(1e-8, None), (0., .999)],
                       args=(self.excitation, self.counts, self.elapsed, self.exposure))
        if not fit.success:
            raise RuntimeError(f"Hawkes likelihood optimization failed: {fit.message}")
        return tuple(fit.x)


class EventHistory:
    def __init__(self, times: np.ndarray, decay: float):
        self.times, self.counts = np.unique(times, return_counts=True)
        self.decay = decay
        self.before = history_before(self.times, self.counts, decay)

    def state(self, grid: np.ndarray, *, inclusive: bool = True) -> np.ndarray:
        indices = np.searchsorted(self.times, grid, side="right" if inclusive else "left") - 1
        values = np.zeros(len(grid))
        selected = indices >= 0
        prior = indices[selected]
        values[selected] = (self.before[prior] + self.counts[prior]) * np.exp(
            -self.decay * (grid[selected] - self.times[prior]))
        return values

    def window(self, start: float, end: float) -> ArrivalWindow:
        left, right = np.searchsorted(self.times, [start, end])
        initial, terminal = self.state(np.array([start, end]), inclusive=False)
        counts = self.counts[left:right]
        exposure = counts.sum() + initial - terminal
        return ArrivalWindow(self.decay * self.before[left:right], counts, end - start, exposure)
