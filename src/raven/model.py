"""Ridge baseline with purged, embargoed time-series cross-validation.

Cross-validation
    The time axis is cut into K consecutive blocks; each block is the test set once.
    Training uses every other sample EXCEPT:
      - purge: samples whose target window [t, t+h] overlaps the test block, and samples
        whose feature window (up to `lookback` s back) overlaps it;
      - embargo: samples in the `embargo` seconds right after the test block.
    So no training label overlaps a test label (Lopez de Prado 2018, ch. 7). Training
    uses data from both sides of the test block: fine for a first look at a stationary
    signal, but the final evaluation is a single forward split on the holdout.

Scaling
    StandardScaler is fitted on the training samples of each fold only.

Metrics (per fold, then mean and std over folds)
    r2_vs_zero   1 - sum((y - yhat)^2) / sum(y^2): skill against always predicting 0
    ic           Spearman rank correlation between yhat and y
    rmse
    hit_rate@θ   share of correct signs among samples with |y| > θ bps (θ in THETAS)
    coverage     share of grid samples usable (book_ok and no missing feature)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

THETAS = (0.0, 0.5, 1.0, 2.0, 5.0)


def purged_folds(t_s: np.ndarray, k: int, horizon_s: float, lookback_s: float, embargo_s: float):
    """Yield (train_idx, test_idx) for K contiguous test blocks with purge + embargo.

    t_s: sample times in seconds, sorted.
    """
    n = len(t_s)
    edges = np.linspace(0, n, k + 1).astype(int)
    for i in range(k):
        test = np.arange(edges[i], edges[i + 1])
        if len(test) == 0:
            continue
        t0, t1 = t_s[test[0]], t_s[test[-1]]
        # a training sample at time u uses features from [u - lookback, u] and its label
        # from [u, u + h]; drop it if that span touches [t0, t1 + h], or is in the embargo
        lo = t0 - horizon_s                      # label would reach into the test block
        hi = t1 + horizon_s + max(lookback_s, embargo_s)
        keep = (t_s < lo) | (t_s > hi)
        train = np.flatnonzero(keep)
        yield train, test


def metrics(y: np.ndarray, yhat: np.ndarray) -> dict:
    out = {"n": len(y),
           "r2_vs_zero": 1 - np.sum((y - yhat) ** 2) / np.sum(y ** 2),
           "ic": spearmanr(yhat, y).statistic if len(y) > 2 else np.nan,
           "rmse": float(np.sqrt(np.mean((y - yhat) ** 2)))}
    for th in THETAS:
        m = np.abs(y) > th
        out[f"hit@{th}"] = float(np.mean(np.sign(yhat[m]) == np.sign(y[m]))) if m.any() else np.nan
        out[f"n@{th}"] = int(m.sum())
    return out


def cross_validate(df: pd.DataFrame, features: list[str], target: str, horizon_s: float,
                   k: int = 5, alpha: float = 10.0, lookback_s: float = 60.0,
                   embargo_s: float = 60.0) -> tuple[pd.DataFrame, np.ndarray]:
    """Purged K-fold ridge. Returns (per-fold metrics, out-of-fold predictions)."""
    usable = df["book_ok"].to_numpy() & df[features + [target]].notna().all(axis=1).to_numpy()
    d = df.loc[usable].reset_index(drop=True)
    t_s = d["t"].to_numpy() / 1e6
    X, y = d[features].to_numpy(), d[target].to_numpy()
    rows = []
    oof = np.full(len(d), np.nan)
    for i, (tr, te) in enumerate(purged_folds(t_s, k, horizon_s, lookback_s, embargo_s)):
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(X[tr], y[tr])
        p = model.predict(X[te])
        oof[te] = p
        r = metrics(y[te], p)
        r.update({"fold": i, "n_train": len(tr),
                  "test_start": pd.to_datetime(t_s[te[0]], unit="s", utc=True)})
        rows.append(r)
    res = pd.DataFrame(rows)
    res.attrs["coverage"] = float(usable.mean())
    res.attrs["oof"] = oof
    return res, usable


def summary(res: pd.DataFrame) -> dict:
    """Mean and std over folds of the main metrics, plus coverage."""
    cols = ["r2_vs_zero", "ic", "rmse"] + [f"hit@{th}" for th in THETAS]
    out = {c: (round(float(res[c].mean()), 4), round(float(res[c].std()), 4)) for c in cols}
    out["folds_with_positive_r2"] = int((res["r2_vs_zero"] > 0).sum())
    out["folds"] = len(res)
    out["coverage"] = round(res.attrs.get("coverage", np.nan), 4)
    return out
