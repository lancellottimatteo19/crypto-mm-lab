"""Online ridge (exponentially weighted ridge regression) on the 1 s grid.

At second i the model first learns from the sample whose label has just become known
(second i - h - 1: its target ended at i - 1), then predicts second i. So a prediction
only uses labels already observed, like a live system.

Forgetting factor lam = 0.5 ** (1 / half_life_s): a sample h seconds old weighs lam^h.
The model keeps the weighted sums A = sum lam^age z z' and b = sum lam^age z y and solves
(A + alpha I) w = b. The penalty alpha does NOT fade, so the system stays well
conditioned for ever. (The first version used the classic RLS update of P = A^-1 with
a fading prior: P grew without bound in directions the data rarely moved, "covariance
wind-up", and its predictions blew up after about 8 days on 2026-12-10.)
Features are standardised with the mean and std of a warm-up window only.
"""
from __future__ import annotations

import numpy as np


def rls_predict(X: np.ndarray, y: np.ndarray, usable: np.ndarray, horizon: int,
                half_life_s: float, alpha: float = 1000.0, warmup: int = 3600) -> np.ndarray:
    """One prediction per row (NaN where not usable or during warm-up).

    X, y, usable: rows are consecutive seconds (row i = second i). Rows with usable False
    are neither learned from nor predicted.
    """
    n, k = X.shape
    lam = 0.5 ** (1 / half_life_s)
    first = np.flatnonzero(usable)
    if len(first) == 0:
        return np.full(n, np.nan)
    w_end = first[0] + warmup
    warm = usable.copy()
    warm[w_end:] = False
    mu, sd = X[warm].mean(axis=0), X[warm].std(axis=0)
    sd[sd == 0] = 1
    Z = np.c_[np.ones(n), (X - mu) / sd]
    A = np.zeros((k + 1, k + 1))
    b = np.zeros(k + 1)
    pen = np.eye(k + 1) * alpha
    pen[0, 0] = 1e-8                    # intercept: (almost) no penalty
    w = np.zeros(k + 1)
    out = np.full(n, np.nan)
    for i in range(n):
        j = i - horizon - 1
        if j >= 0 and usable[j]:
            z = Z[j]
            A *= lam
            b *= lam
            A += np.outer(z, z)
            b += z * y[j]
            w = np.linalg.solve(A + pen, b)
        if i >= w_end and usable[i]:
            out[i] = Z[i] @ w
    return out
