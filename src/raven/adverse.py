"""Where does adverse selection come from? Decomposition over simulated passive fills.

For each simulated passive fill at the spot best:
    adverse_bps = -side * (spot mid 5 s after the fill / our price - 1) * 1e4
    side = +1 for a buy, -1 for a sell; positive adverse = the price moved against us.

Three candidate sources, each measured as of `t_fill - reaction_ms` (ts_local <= t, so
only messages already received), and signed so that a positive value means "against us":
    cross-market (arbitrage)  perp mid return over the last 100 ms and 500 ms, and the
                              spot-perp basis (perp mid / spot mid - 1)
    book flow                 queue imbalance at the spot best
    split orders              signed aggressive spot volume and trade-count imbalance
                              over the last 10 s and 30 s
Sign convention: for a buy fill the danger is a falling price, so each raw value x
(positive = upward pressure) enters as -side * x.

Two measures:
    explained variance   out-of-sample R² of OLS of adverse_bps on each group alone,
                         groups added one at a time, and each group's unique part
                         (R² of all groups minus R² without it)
    avoidance            a market maker cancels the quotes that each group's model
                         (trained on other time blocks) flags as the most dangerous
                         `cancel_share` of fills. Reported: share of the total adverse
                         loss avoided, and the average adverse of the fills kept
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from .features import S, asof, window_sum

GROUPS = {
    "cross_market": ["perp_ret_100ms", "perp_ret_500ms", "basis_bps"],
    "book_flow": ["queue_imbalance"],
    "split_orders": ["signed_vol_10s", "signed_vol_30s", "count_imb_10s", "count_imb_30s"],
}


def fill_table(fills: pd.DataFrame, assumption: str = "prudent") -> pd.DataFrame:
    """Filled orders of one queue assumption: t_fill, side (+1/-1), price."""
    f = fills[(fills["assumption"] == assumption) & (fills["status"] == "filled")].copy()
    f["t_fill"] = (f["t0"] + f["time_to_fill_s"] * 1e6).round().astype(np.int64)
    f["side_sign"] = np.where(f["side"] == "buy", 1.0, -1.0)
    return f.sort_values("t_fill").reset_index(drop=True)[["t0", "t_fill", "side", "side_sign", "price"]]


def add_measures(f: pd.DataFrame, d: dict, horizon_s: float = 5.0, reaction_ms: float = 0.0,
                 anchor: str = "t_fill") -> pd.DataFrame:
    """Adverse move after each fill, and the source variables as of `anchor` - reaction.

    anchor "t_fill": just before the fill (could we have pulled the quote in time?)
    anchor "t0":     when the quote was placed (should we have quoted that side at all?)
    """
    f = f.copy()
    sbt, pbt, tr = d["s_bt"], d["p_bt"], d["s_tr"]
    s_ts, p_ts = sbt["ts_local"].to_numpy(), pbt["ts_local"].to_numpy()
    s_mid = ((sbt["bid_px"] + sbt["ask_px"]) / 2).to_numpy()
    p_mid = ((pbt["bid_px"] + pbt["ask_px"]) / 2).to_numpy()
    qi = ((sbt["bid_qty"] - sbt["ask_qty"]) / (sbt["bid_qty"] + sbt["ask_qty"])).to_numpy()
    side = f["side_sign"].to_numpy()
    t = f["t_fill"].to_numpy()

    after = asof(s_ts, s_mid, t + int(horizon_s * S))
    f["adverse_bps"] = -side * (after / f["price"].to_numpy() - 1) * 1e4

    tk = f[anchor].to_numpy() - int(reaction_ms * 1000)   # what we know when we can still react
    p_now = asof(p_ts, p_mid, tk)
    raw = {
        "perp_ret_100ms": (p_now / asof(p_ts, p_mid, tk - 100_000) - 1) * 1e4,
        "perp_ret_500ms": (p_now / asof(p_ts, p_mid, tk - 500_000) - 1) * 1e4,
        "basis_bps": (p_now / asof(s_ts, s_mid, tk) - 1) * 1e4,
        "queue_imbalance": asof(s_ts, qi, tk),
    }
    tts = tr["ts_local"].to_numpy()
    buy_aggr = ~tr["is_buyer_maker"].to_numpy()
    sv = np.where(buy_aggr, 1.0, -1.0) * tr["qty"].to_numpy()
    sc = np.where(buy_aggr, 1.0, -1.0)
    ones = np.ones(len(tts))
    for w in (10, 30):
        raw[f"signed_vol_{w}s"] = window_sum(tts, sv, tk, w)
        n = window_sum(tts, ones, tk, w)
        raw[f"count_imb_{w}s"] = np.divide(window_sum(tts, sc, tk, w), n, out=np.zeros_like(n), where=n > 0)
    # positive raw = upward pressure; danger for a buy is downward -> -side * x
    for k, v in raw.items():
        f[k] = -side * v
    return f.dropna().reset_index(drop=True)


def time_folds(t: np.ndarray, k: int = 5, gap_s: float = 35.0):
    """K contiguous time blocks; training drops samples within gap_s of the test block
    (a fill's outcome looks 5 s ahead and its features up to 30 s back)."""
    edges = np.linspace(0, len(t), k + 1).astype(int)
    for i in range(k):
        te = np.arange(edges[i], edges[i + 1])
        lo, hi = t[te[0]] - gap_s * S, t[te[-1]] + gap_s * S
        tr = np.flatnonzero((t < lo) | (t > hi))
        yield tr, te


def oos_predict(f: pd.DataFrame, cols: list[str], k: int = 5) -> np.ndarray:
    pred = np.full(len(f), np.nan)
    X, y, t = f[cols].to_numpy(), f["adverse_bps"].to_numpy(), f["t_fill"].to_numpy()
    for tr, te in time_folds(t, k):
        pred[te] = LinearRegression().fit(X[tr], y[tr]).predict(X[te])
    return pred


def r2(y, p) -> float:
    """Out-of-sample R² against the mean adverse move of the whole sample."""
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def explained_variance(f: pd.DataFrame) -> pd.DataFrame:
    y = f["adverse_bps"].to_numpy()
    names = list(GROUPS)
    all_cols = sum(GROUPS.values(), [])
    r_all = r2(y, oos_predict(f, all_cols))
    rows, so_far = [], []
    prev = 0.0
    for g in names:
        so_far += GROUPS[g]
        r_cum = r2(y, oos_predict(f, so_far))
        without = [c for c in all_cols if c not in GROUPS[g]]
        rows.append({"group": g,
                     "r2_alone": r2(y, oos_predict(f, GROUPS[g])),
                     "r2_added_in_order": r_cum - prev,
                     "r2_unique": r_all - r2(y, oos_predict(f, without))})
        prev = r_cum
    out = pd.DataFrame(rows)
    out.attrs["r2_all"] = r_all
    return out


def avoidance(f: pd.DataFrame, cancel_share: float = 0.2) -> pd.DataFrame:
    """Cancel the `cancel_share` most dangerous fills according to each model."""
    y = f["adverse_bps"].to_numpy()
    total_loss = y[y > 0].sum()
    rows = [{"rule": "no cancel", "fills_kept": 1.0, "mean_adverse_kept": y.mean(),
             "loss_avoided_share": 0.0, "net_adverse_avoided_share": 0.0}]
    sets = {**{g: c for g, c in GROUPS.items()}, "all three": sum(GROUPS.values(), [])}
    rng = np.random.default_rng(0)
    sets_pred = {name: oos_predict(f, cols) for name, cols in sets.items()}
    sets_pred["random (control)"] = rng.random(len(f))
    for name, p in sets_pred.items():
        cut = np.quantile(p, 1 - cancel_share)
        drop = p > cut
        kept = y[~drop]
        rows.append({"rule": name, "fills_kept": float((~drop).mean()),
                     "mean_adverse_kept": float(kept.mean()),
                     "loss_avoided_share": float(y[drop & (y > 0)].sum() / total_loss),
                     "net_adverse_avoided_share": float(y[drop].sum() / y.sum())})
    return pd.DataFrame(rows)
