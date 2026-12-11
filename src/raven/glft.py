"""Stationary GLFT quote approximation in price units and BTC."""

from dataclasses import dataclass, field
from math import exp, isfinite, log1p, sqrt


@dataclass(frozen=True)
class GLFTQuotes:
    arrival_rate: float
    decay: float
    gamma: float
    size: float
    base_width: float = field(init=False)
    risk_coefficient: float = field(init=False)

    def __post_init__(self):
        parameters = (self.arrival_rate, self.decay, self.gamma, self.size)
        if any(not isfinite(value) or value <= 0 for value in parameters):
            raise ValueError("GLFT requires positive finite A, k, gamma and order size.")
        x = self.gamma * self.size / self.decay
        object.__setattr__(self, "base_width", log1p(x) / (self.gamma * self.size))
        coefficient = sqrt(self.gamma / (2 * self.arrival_rate * self.size * self.decay))
        object.__setattr__(self, "risk_coefficient", coefficient * exp(.5 * (1 / x + 1) * log1p(x)))

    def prices(self, mid, inventory, sigma, shift=0.0, inventory_penalty=0.0):
        if not isfinite(inventory_penalty) or inventory_penalty < 0:
            raise ValueError("The running inventory penalty must be finite and nonnegative.")
        # A running cash cost phi*q² adds gamma*phi*q² to the CARA risk term.
        effective_sigma = sqrt(sigma**2 + 2 * inventory_penalty / self.gamma)
        skew = self.risk_coefficient * effective_sigma
        center = mid - skew * inventory + shift
        half_spread = self.base_width + self.size * skew / 2
        return center - half_spread, center + half_spread
