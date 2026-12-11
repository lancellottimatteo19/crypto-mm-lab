"""Backtest protocol for the next race: a family of variants -> honest numbers.

1. Every variant ever tried goes into one matrix X (periods x variants) of results net of costs; a variant that is
   not trading in a period has 0, not NaN.
2. `ras.evaluate` on the whole sample: the data-snooping haircut 2 R_hat and a lower bound for every variant together.
3. `walk_forward`: the variant chosen on the past only, period after period. Its out-of-sample curve is what the search
   would really have earned; compare it with the in-sample best (selection decay).
4. `q_windows`: the race score Q on every window of the race's length (daily returns), because a race is won on Q,
   not on Sharpe: the distribution of Q over many windows, not one number.

Decision rule: a variant goes live only if its practical RAS bound is above 0 after costs and the walk-forward
choice is positive out of sample. The theoretical bound is reported as the strict claim.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .ras import evaluate, report                 # noqa: F401  (re-exported for studies)

LAMBDA, C, EPS = 1.5, .05, .005                 # the organisers' scoring of Perpetual Alpha 2026


def q_score(daily: np.ndarray) -> float:
    """The race score: (max(R,0)+eps) / (|R| + lambda sigma sqrt(n) + c), R compounded, sigma sample std."""
    r = np.asarray(daily, float)
    R = np.prod(1 + r) - 1
    return (max(R, 0) + EPS) / (abs(R) + LAMBDA * r.std(ddof=1) * np.sqrt(len(r)) + C)


def q_windows(daily: pd.DataFrame, n: int = 18, stride: int = 1) -> pd.DataFrame:
    """Q of every column on every window of n daily returns: median, 10% worst, share of windows with Q above flat."""
    flat = q_score(np.zeros(n) + 1e-12)
    out = {}
    for c in daily.columns:
        r = daily[c].fillna(0).to_numpy()
        qs = np.array([q_score(r[i:i + n]) for i in range(0, len(r) - n + 1, stride)])
        if not len(qs):
            continue
        out[c] = dict(windows=len(qs), Q_median=np.median(qs), Q_10=np.quantile(qs, .1), above_flat=np.mean(qs > flat))
    return pd.DataFrame(out).T.sort_values('Q_median', ascending=False)


def walk_forward(X: pd.DataFrame, train: int, step: int = 1, criterion=None) -> pd.DataFrame:
    """Choose, at each step, the column with the best criterion on the last `train` periods; hold it `step` periods.

    criterion(window) -> Series of scores (default: mean / std, the in-sample Sharpe). Returns per period: the chosen
    variant and its result, next to the in-sample-best variant's result over the same periods.
    """
    criterion = criterion or (lambda w: w.mean() / w.std(ddof=1).replace(0, np.nan))
    X = X.fillna(0)
    rows = []
    for s in range(train, len(X), step):
        w = X.iloc[s - train:s]
        sc = criterion(w).dropna()
        if sc.empty:
            continue
        pick = sc.idxmax()
        for t in range(s, min(s + step, len(X))):
            rows.append((X.index[t], pick, X.iloc[t][pick]))
    wf = pd.DataFrame(rows, columns=['period', 'choice', 'result']).set_index('period')
    best = (X.mean() / X.std(ddof=1)).idxmax()
    wf['best_in_hindsight'] = X.loc[wf.index, best]
    return wf


def wf_summary(wf: pd.DataFrame, per_day: float = 1.) -> str:
    k = np.sqrt(per_day)
    sh = lambda s: s.mean() / s.std(ddof=1) * k if s.std(ddof=1) > 0 else np.nan
    return (f'walk-forward: Sharpe {sh(wf.result):+.3f} out of sample against {sh(wf.best_in_hindsight):+.3f} '
            f'for the best choice in hindsight, same periods; variants chosen {wf.choice.nunique()}, '
            f'switches {int((wf.choice != wf.choice.shift()).sum() - 1)}')
