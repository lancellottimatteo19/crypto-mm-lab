"""Features and targets on a 1-second grid, using only data that had arrived (ts_local <= t).

Grid
    t = every whole second between `start` and `end`. At each t a feature only uses rows
    with ts_local <= t ("as of" t). The target uses the spot mid at t + h, also as of
    arrival time, so it is what the program would have seen h seconds later.

Features (computed for spot "s_" and perpetual "p_")
    qi            queue imbalance at the best: (bid_qty - ask_qty) / (bid_qty + ask_qty),
                  from bookTicker
    spread_bps    (ask - bid) / mid, from bookTicker
    ofi_m_W       order-flow imbalance at book level m = 1..10, summed over the last W s
                  (W = 1, 5). Multi-level OFI (MLOFI, Xu, Varma & Hu 2019), computed between
                  consecutive rows of the rebuilt book; only pairs of valid rows count
    trades_W      number of aggTrades in the last W s (W = 5, 30)
    signed_vol_W  buyer-initiated minus seller-initiated quantity in the last W s
    rv_W          realised variance of 1 s log mid returns over the last W s (W = 30, 60),
                  in bps^2
    basis_bps     perpetual mid / spot mid - 1 (bps), and its change over 5 s
    ret_W         past spot mid return over the last W s (W = 5, 30), in bps
Flags
    book_ok       both rebuilt books are valid at t and were valid for the whole last 5 s
                  (the longest OFI window). Rows with book_ok False are kept, marked.
Targets
    y_5, y_30     future spot mid log return over 5 s and 30 s, in bps
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import io
from .book import build_book

S = 1_000_000
LEVELS = 10
OFI_WINDOWS = (1, 5)
TRADE_WINDOWS = (5, 30)
RV_WINDOWS = (30, 60)
HORIZONS = (5, 30)


def asof(ts: np.ndarray, values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Last value with ts <= grid time (NaN before the first row). ts must be sorted."""
    idx = np.searchsorted(ts, grid, side="right") - 1
    out = np.full(len(grid), np.nan)
    ok = idx >= 0
    out[ok] = values[idx[ok]]
    return out


def window_sum(ts: np.ndarray, values: np.ndarray, grid: np.ndarray, w_s: float) -> np.ndarray:
    """Sum of values with grid - w < ts <= grid (cumulative sums, so O(n))."""
    c = np.concatenate([[0.0], np.cumsum(values)])
    hi = np.searchsorted(ts, grid, side="right")
    lo = np.searchsorted(ts, grid - int(w_s * S), side="right")
    return c[hi] - c[lo]


def book_ofi(book: pd.DataFrame, levels: int = LEVELS) -> np.ndarray:
    """OFI per level between consecutive book rows (n x levels); 0 where a row is invalid.

    Bid flow at level m: +q_new if the price went up, q_new - q_old if equal, -q_old if
    down. Ask flow: +q_new if the price went down, q_new - q_old if equal, -q_old if up.
    OFI = bid flow - ask flow (positive = buying pressure).
    """
    bp = book[[f"bid_px_{i}" for i in range(1, levels + 1)]].to_numpy()
    bq = book[[f"bid_qty_{i}" for i in range(1, levels + 1)]].to_numpy()
    ap = book[[f"ask_px_{i}" for i in range(1, levels + 1)]].to_numpy()
    aq = book[[f"ask_qty_{i}" for i in range(1, levels + 1)]].to_numpy()
    out = np.zeros_like(bp)
    pbp, pbq, pap, paq = bp[:-1], bq[:-1], ap[:-1], aq[:-1]
    nbp, nbq, nap, naq = bp[1:], bq[1:], ap[1:], aq[1:]
    eb = np.where(nbp > pbp, nbq, np.where(nbp == pbp, nbq - pbq, -pbq))
    ea = np.where(nap < pap, naq, np.where(nap == pap, naq - paq, -paq))
    ofi = eb - ea
    v = book["book_valid"].to_numpy()
    pair_ok = v[1:] & v[:-1]
    ofi = np.where(pair_ok[:, None] & np.isfinite(ofi), ofi, 0.0)
    out[1:] = ofi
    return out


def invalid_in_window(book: pd.DataFrame, grid: np.ndarray, w_s: float) -> np.ndarray:
    """True if the book was invalid at t or at any row in the last w seconds."""
    ts = book["ts_local"].to_numpy()
    bad = (~book["book_valid"].to_numpy()).astype(float)
    now_bad = asof(ts, bad, grid)
    return (window_sum(ts, bad, grid, w_s) > 0) | (now_bad != 0)   # NaN (no row yet) -> bad


def load_inputs(data_dir, start, end, cache_dir: str | Path | None = None) -> dict:
    """Read bookTicker, aggTrade and rebuilt books for both markets (book cached if asked)."""
    pad = 120 * S                                   # history needed before the first t
    s_us, e_us = io.to_us(start) - pad, io.to_us(end) + 60 * S
    d = {}
    for tag, venue in (("s", "binance_spot"), ("p", "binance_um")):
        d[f"{tag}_bt"] = io.load(data_dir, venue, "bookTicker", s_us, e_us,
                                 columns=["bid_px", "bid_qty", "ask_px", "ask_qty"]).to_pandas()
        d[f"{tag}_tr"] = io.load(data_dir, venue, "aggTrade", s_us, e_us,
                                 columns=["price", "qty", "is_buyer_maker"]).to_pandas()
        cache = Path(cache_dir) / f"book_{venue}_{s_us}_{e_us}.parquet" if cache_dir else None
        if cache is not None and cache.exists():
            d[f"{tag}_book"] = pd.read_parquet(cache)
        else:
            d[f"{tag}_book"], _ = build_book(data_dir, venue, s_us, e_us)
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                d[f"{tag}_book"].to_parquet(cache)
    return d


def make_features(d: dict, start, end) -> pd.DataFrame:
    """Feature + target table on the 1 s grid. One row per second, indexed by t (us)."""
    grid = np.arange(io.to_us(start), io.to_us(end), S, dtype=np.int64)
    f = {"t": grid}
    mids = {}
    for tag in ("s", "p"):
        bt = d[f"{tag}_bt"]
        ts = bt["ts_local"].to_numpy()
        bid, ask = bt["bid_px"].to_numpy(), bt["ask_px"].to_numpy()
        bq, aq = bt["bid_qty"].to_numpy(), bt["ask_qty"].to_numpy()
        mid = (bid + ask) / 2
        m_t = asof(ts, mid, grid)
        mids[tag] = (ts, mid, m_t)
        f[f"{tag}_qi"] = asof(ts, (bq - aq) / (bq + aq), grid)
        f[f"{tag}_spread_bps"] = asof(ts, (ask - bid) / mid * 1e4, grid)

        book = d[f"{tag}_book"]
        bts = book["ts_local"].to_numpy()
        ofi = book_ofi(book)
        for w in OFI_WINDOWS:
            for m in range(LEVELS):
                f[f"{tag}_ofi{m + 1}_{w}s"] = window_sum(bts, ofi[:, m], grid, w)
        f[f"{tag}_book_bad"] = invalid_in_window(book, grid, max(OFI_WINDOWS))

        tr = d[f"{tag}_tr"]
        tts = tr["ts_local"].to_numpy()
        sign = np.where(tr["is_buyer_maker"].to_numpy(), -1.0, 1.0)   # buyer is maker -> seller hit
        for w in TRADE_WINDOWS:
            f[f"{tag}_trades_{w}s"] = window_sum(tts, np.ones(len(tts)), grid, w)
            f[f"{tag}_signed_vol_{w}s"] = window_sum(tts, sign * tr["qty"].to_numpy(), grid, w)

        # realised variance from the 1 s grid of mids (past only)
        lm = np.log(m_t)
        r1 = np.diff(lm, prepend=np.nan) * 1e4
        for w in RV_WINDOWS:
            f[f"{tag}_rv_{w}s"] = pd.Series(r1 ** 2).rolling(w, min_periods=w).sum().to_numpy()

    s_mid, p_mid = mids["s"][2], mids["p"][2]
    basis = (p_mid / s_mid - 1) * 1e4
    f["basis_bps"] = basis
    f["basis_chg_5s"] = basis - np.r_[np.full(5, np.nan), basis[:-5]]
    ls = np.log(s_mid)
    for w in (5, 30):
        f[f"ret_{w}s"] = (ls - np.r_[np.full(w, np.nan), ls[:-w]]) * 1e4
    # p_ret: perpetual often leads spot
    lp = np.log(p_mid)
    f["p_ret_5s"] = (lp - np.r_[np.full(5, np.nan), lp[:-5]]) * 1e4

    # targets: spot mid as seen h seconds later (as of arrival)
    sts, smid, _ = mids["s"]
    for h in HORIZONS:
        fut = asof(sts, smid, grid + h * S)
        f[f"y_{h}"] = np.log(fut / s_mid) * 1e4

    df = pd.DataFrame(f)
    df["book_ok"] = ~(df.pop("s_book_bad") | df.pop("p_book_bad"))
    return df


FEATURES_EXCLUDE = {"t", "book_ok"} | {f"y_{h}" for h in HORIZONS}


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in FEATURES_EXCLUDE]
