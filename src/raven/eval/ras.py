"""Rademacher Anti-Serum (RAS): a lower bound on the true performance of every strategy of a family at once.

After G. Paleologo, "The Rademacher Antiserum Against Backtesting Bites" (Bank of America, 16 Sep 2024) and chapter 5
of "The Elements of Quantitative Investing". X is a T x N matrix: one row per period, one column per variant, every
variant ever tried on these data (the search is paid for only if all of it is in X). For the information ratio the
columns are standardised, so theta_hat is the per-period Sharpe ratio.

    R_hat = E_eps[ max_n eps' x_n / T ]          eps = +-1 at random (here in blocks, for serially dependent periods)

With probability >= 1 - delta, for all n together:
    IR:  theta_n >= theta_hat_n - 2 R_hat - 3 sqrt(2 log(2/delta) / T) - sqrt(2 log(2N/delta) / T)
    IC:  theta_n >= theta_hat_n - 2 R_hat - 2 sqrt(log(2/delta) / T)

With blocks of b periods, T in the error terms is the number of blocks (the dependent periods count once).

The theoretical error terms are finite-sample worst cases and very wide for short samples (the slides' own caveat).
`evaluate` also gives a practical bound: theta_hat - 2 R_hat - z_(1-delta) x block standard error, i.e. the
data-snooping haircut of the paper plus a usual one-sided confidence interval. Use the theoretical one to claim,
the practical one to rank and to decide what deserves a live trial.
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd


def _blocks(T: int, b: int) -> np.ndarray:
    """Block index of every period (consecutive periods share a sign)."""
    return np.arange(T) // max(int(b), 1)


def standardise(X: np.ndarray) -> np.ndarray:
    """Columns divided by their own standard deviation: the mean becomes the per-period Sharpe ratio."""
    X = np.asarray(X, float)
    sd = X.std(axis=0, ddof=1)
    sd[~np.isfinite(sd) | (sd == 0)] = np.inf          # a constant column has no information: it becomes 0
    return X / sd


def rademacher(X: np.ndarray, draws: int = 2000, block: int = 1, seed: int = 0, chunk: int = 250) -> float:
    """Empirical Rademacher complexity of the columns of X (T x N), with block signs."""
    X = np.asarray(X, float)
    T = X.shape[0]
    idx = _blocks(T, block)
    nb = idx[-1] + 1
    # eps' x / T with block-constant eps = sum over blocks of eps_k * (block sum) / T
    S = np.zeros((nb, X.shape[1]))
    np.add.at(S, idx, X)
    rng = np.random.default_rng(seed)
    tot, done = 0., 0
    while done < draws:
        k = min(chunk, draws - done)
        E = rng.choice((-1., 1.), size=(k, nb))
        tot += (E @ S / T).max(axis=1).sum()
        done += k
    return tot / draws


def theoretical_error(T_eff: int, N: int, delta: float = .05, kind: str = 'ir') -> float:
    if kind == 'ic':
        return 2 * math.sqrt(math.log(2 / delta) / T_eff)
    return 3 * math.sqrt(2 * math.log(2 / delta) / T_eff) + math.sqrt(2 * math.log(2 * N / delta) / T_eff)


def evaluate(X, names=None, kind: str = 'ir', delta: float = .05, block: int = 1, draws: int = 2000, seed: int = 0,
           per_day: float | None = None) -> tuple[pd.DataFrame, dict]:
    """RAS of a family. X: T x N (DataFrame or array) of per-period results, costs included, NaN = 0 (not trading).

    kind 'ir': columns standardised, theta = per-period Sharpe. kind 'ic': X already in [-1, 1].
    per_day: periods per day, to also print the daily Sharpe (theta x sqrt(per_day)).
    Returns (table sorted by practical bound, summary dict).
    """
    if isinstance(X, pd.DataFrame):
        names = list(X.columns) if names is None else names
        X = X.to_numpy(float)
    X = np.nan_to_num(np.asarray(X, float))
    T, N = X.shape
    names = list(range(N)) if names is None else list(names)
    Z = standardise(X) if kind == 'ir' else np.clip(X, -1, 1)
    theta = Z.mean(axis=0)
    R = rademacher(Z, draws=draws, block=block, seed=seed)
    idx = _blocks(T, block)
    nb = int(idx[-1] + 1)
    S = np.zeros((nb, N))
    np.add.at(S, idx, Z)
    se = S.std(axis=0, ddof=1) * math.sqrt(nb) / T             # standard error of the mean, blocks as units
    err = theoretical_error(nb, N, delta, kind)
    z = NormalDist().inv_cdf(1 - delta)
    with np.errstate(invalid='ignore', divide='ignore'):
        tst = np.where(se > 0, theta / np.where(se > 0, se, 1), 0.)
    t = pd.DataFrame(dict(variant=names, theta=theta, t_stat=tst, practical_bound=theta - 2 * R - z * se,
                          theoretical_bound=theta - 2 * R - err))
    t['passes_practical'] = t.practical_bound > 0
    t['passes_theoretical'] = t.theoretical_bound > 0
    if per_day:
        k = math.sqrt(per_day)
        for c in ('theta', 'practical_bound', 'theoretical_bound'):
            t[c + '_day'] = t[c] * k
    summary = dict(T=T, N=N, blocks=nb, R_hat=R, snooping=2 * R, theoretical_error=err, delta=delta,
                 best=t.loc[t.theta.idxmax(), 'variant'], theta_max=float(theta.max()),
                 n_practical=int(t.passes_practical.sum()), n_theoretical=int(t.passes_theoretical.sum()))
    return t.sort_values('practical_bound', ascending=False).reset_index(drop=True), summary


def report(t: pd.DataFrame, r: dict, title: str, top: int = 10, per_day: float | None = None) -> str:
    k = math.sqrt(per_day) if per_day else 1.
    u = 'per day' if per_day else 'per period'
    s = [f'== {title}',
         f'T {r["T"]} periods ({r["blocks"]} blocks), N {r["N"]} variants | R_hat {r["R_hat"] * k:.3f}, '
         f'search haircut 2R {r["snooping"] * k:.3f}, theoretical error {r["theoretical_error"] * k:.3f} (Sharpe {u})',
         f'best: {r["best"]} with Sharpe {r["theta_max"] * k:+.3f} {u} | pass: practical {r["n_practical"]}, '
         f'theoretical {r["n_theoretical"]} of {r["N"]}']
    cols = ['variant', 'theta', 't_stat', 'practical_bound', 'theoretical_bound']
    v = t[cols].head(top).copy()
    for c in ('theta', 'practical_bound', 'theoretical_bound'):
        v[c] = (v[c] * k).round(3)
    v['t_stat'] = v.t_stat.round(1)
    s.append(v.to_string(index=False))
    return '\n'.join(s)
