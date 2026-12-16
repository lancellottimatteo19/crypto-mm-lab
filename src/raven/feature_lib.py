"""Library of features on the 1-second grid, with a cache per hour.

Every feature lives here, once. An experiment only names the columns it wants
(see experiments/*/config.yaml and scripts/run_experiment.py).

Two kinds of feature
    Block groups    read raw data for one hour (plus some history before it) and return
                    one row per second of that hour. They are cached on disk per hour, so
                    a group is computed once; the cache is keyed by the group's source
                    code, so editing a group recomputes it automatically.
    Grid features   computed on the full 1 s table from block columns (moving averages,
                    past returns). Cheap, never cached.

Causality: a value at second t only uses rows with ts_local <= t. The targets y_h are
the only columns that look ahead (spot mid as seen h seconds later).

To add a feature: write a function, decorate it with @block_group(...) or @grid_feature(...),
list its column names. Nothing else changes.
"""
from __future__ import annotations

import hashlib
import inspect
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import io
from .book import build_book
from .features import HORIZONS, S, asof, window_sum

HOUR = 3600 * S


@dataclass
class BlockGroup:
    name: str
    columns: tuple[str, ...]
    func: Callable          # func(data, times) -> dict of column -> array (len(times))

    @property
    def version(self) -> str:
        return hashlib.sha1(inspect.getsource(self.func).encode()).hexdigest()[:8]


@dataclass
class GridFeature:
    name: str
    columns: tuple[str, ...]
    needs: tuple[str, ...]  # block columns it is computed from
    func: Callable          # func(table) -> dict of column -> array
    history_s: int          # seconds of grid history it needs before the first t


BLOCK_GROUPS: dict[str, BlockGroup] = {}
GRID_FEATURES: dict[str, GridFeature] = {}


def block_group(name, columns):
    def register(func):
        BLOCK_GROUPS[name] = BlockGroup(name, tuple(columns), func)
        return func
    return register


def grid_feature(name, columns, needs, history_s=0):
    def register(func):
        GRID_FEATURES[name] = GridFeature(name, tuple(columns), tuple(needs), func, history_s)
        return func
    return register


# ---------------------------------------------------------------- helpers

# Several groups read the same quotes for the same hour. build_table computes all groups
# of one hour together and sets _HOUR; _quotes then reads one wide window per venue and
# hour once and returns slices of it (2026-12-16 profile: 21 reads -> 2 per hour).
QUOTE_PAD_BEFORE_S, QUOTE_PAD_AFTER_S = 700, 40
_HOUR: dict = {"start": None}
_QUOTE_MEMO: dict = {}


def _quotes(data, venue, start, end):
    h = _HOUR["start"]
    start, end = int(start), int(end)
    lo, hi = (h - QUOTE_PAD_BEFORE_S * S, h + HOUR + QUOTE_PAD_AFTER_S * S) if h is not None else (None, None)
    if h is None or start < lo or end > hi:
        return io.load(data, venue, "bookTicker", start, end,
                       columns=["bid_px", "bid_qty", "ask_px", "ask_qty"]).to_pandas()
    key = (str(data), venue, h)
    if key not in _QUOTE_MEMO:
        _QUOTE_MEMO.clear() if len(_QUOTE_MEMO) >= 2 else None       # keep this hour only
        _QUOTE_MEMO[key] = io.load(data, venue, "bookTicker", lo, hi,
                                   columns=["bid_px", "bid_qty", "ask_px", "ask_qty"]).to_pandas()
    q = _QUOTE_MEMO[key]
    ts = q["ts_local"].to_numpy()
    a, b = np.searchsorted(ts, start, side="left"), np.searchsorted(ts, end, side="left")
    return q.iloc[a:b].reset_index(drop=True)


def _safe_div(a, b):
    return np.divide(a, b, out=np.full(np.shape(a), np.nan, dtype=float), where=b != 0)


def last_change_time(ts: np.ndarray, values: np.ndarray) -> np.ndarray:
    """For each row, the ts_local of the last row where `values` changed (first row counts)."""
    changed = np.r_[True, values[1:] != values[:-1]]
    idx = np.maximum.accumulate(np.where(changed, np.arange(len(values)), 0))
    return ts[idx]


def l1_ofi(bid_px, bid_qty, ask_px, ask_qty) -> np.ndarray:
    """Order-flow imbalance at the best between consecutive quotes (0 for the first row).

    Bid flow: +new qty if the bid went up, change in qty if equal, -old qty if down.
    Ask flow: the mirror image. OFI = bid flow - ask flow (Cont, Kukanov & Stoikov 2014).
    """
    out = np.zeros(len(bid_px))
    if len(bid_px) < 2:
        return out
    pb, nb, pq, nq = bid_px[:-1], bid_px[1:], bid_qty[:-1], bid_qty[1:]
    pa, na, paq, naq = ask_px[:-1], ask_px[1:], ask_qty[:-1], ask_qty[1:]
    eb = np.where(nb > pb, nq, np.where(nb == pb, nq - pq, -pq))
    ea = np.where(na < pa, naq, np.where(na == pa, naq - paq, -paq))
    out[1:] = eb - ea
    return out


# ---------------------------------------------------------------- block groups

@block_group("base", ["s_qi", "p_qi", "s_age", "p_age", "s_log_mid", "p_log_mid",
                      *[f"y_{h}" for h in HORIZONS], *[f"label_age_{h}" for h in HORIZONS]])
def _base(data, times):
    """Queue imbalances (the baseline), quote ages, log mids and the targets."""
    out = {}
    end = times[-1] + S
    for tag, venue in (("s", "binance_spot"), ("p", "binance_um")):
        read_end = end + max(HORIZONS) * S + S if tag == "s" else end
        q = _quotes(data, venue, times[0] - 120 * S, read_end)
        ts = q["ts_local"].to_numpy()
        bq, aq = q["bid_qty"].to_numpy(), q["ask_qty"].to_numpy()
        mid = (q["bid_px"].to_numpy() + q["ask_px"].to_numpy()) / 2
        out[f"{tag}_qi"] = asof(ts, _safe_div(bq - aq, bq + aq), times)
        out[f"{tag}_age"] = (times - asof(ts, ts, times)) / S
        out[f"{tag}_log_mid"] = np.log(asof(ts, mid, times))
        if tag == "s":
            for h in HORIZONS:
                fut = times + h * S
                out[f"y_{h}"] = (np.log(asof(ts, mid, fut)) - out["s_log_mid"]) * 1e4
                out[f"label_age_{h}"] = (fut - asof(ts, ts, fut)) / S
    return out


@block_group("quote_age", ["s_bid_age_log", "s_ask_age_log"])
def _quote_age(data, times):
    """Idea 3: ms since the spot best bid / best ask price last changed, as log(1 + ms).

    Uses 10 minutes of history; an older last change is capped at 10 minutes.
    """
    hist = 600 * S
    q = _quotes(data, "binance_spot", times[0] - hist, times[-1] + S)
    ts = q["ts_local"].to_numpy()
    out = {}
    for side in ("bid", "ask"):
        changed_at = last_change_time(ts, q[f"{side}_px"].to_numpy()).astype(float)
        last = asof(ts, changed_at, times)
        age_ms = np.minimum((times - last) / 1e3, hist / 1e3)
        out[f"s_{side}_age_log"] = np.log1p(age_ms)
    return out


@block_group("microprice", ["s_micro_bps"])
def _microprice(data, times):
    """Idea 4: spot microprice minus mid, in bp of the mid.

    microprice = (bid * ask_qty + ask * bid_qty) / (bid_qty + ask_qty). Algebraically
    it equals half the spread times the queue imbalance, so it overlaps with s_qi.
    """
    q = _quotes(data, "binance_spot", times[0] - 120 * S, times[-1] + S)
    ts = q["ts_local"].to_numpy()
    b, a = q["bid_px"].to_numpy(), q["ask_px"].to_numpy()
    bq, aq = q["bid_qty"].to_numpy(), q["ask_qty"].to_numpy()
    mid = (b + a) / 2
    micro = _safe_div(b * aq + a * bq, bq + aq)
    return {"s_micro_bps": asof(ts, (micro - mid) / mid * 1e4, times)}


@block_group("trade_flow", ["s_signed_vol_15s"])
def _trade_flow(data, times):
    """Idea 2 (second half): buyer- minus seller-initiated spot quantity, last 15 s (BTC)."""
    tr = io.load(data, "binance_spot", "aggTrade", int(times[0] - 20 * S), int(times[-1] + S),
                 columns=["qty", "is_buyer_maker"]).to_pandas()
    ts = tr["ts_local"].to_numpy()
    signed = np.where(tr["is_buyer_maker"].to_numpy(), -1.0, 1.0) * tr["qty"].to_numpy()
    return {"s_signed_vol_15s": window_sum(ts, signed, times, 15)}


OFI_WINDOWS_S = (0.1, 0.5, 1, 5, 15, 30, 60)


def _ofi_name(w):
    return f"s_ofi_{int(w * 1000)}ms" if w < 1 else f"s_ofi_{int(w)}s"


@block_group("ofi_windows", [_ofi_name(w) for w in OFI_WINDOWS_S])
def _ofi_windows(data, times):
    """Idea 6: best-level OFI of spot bookTicker summed over 100 ms ... 60 s (BTC)."""
    q = _quotes(data, "binance_spot", times[0] - 65 * S, times[-1] + S)
    ts = q["ts_local"].to_numpy()
    ofi = l1_ofi(q["bid_px"].to_numpy(), q["bid_qty"].to_numpy(),
                 q["ask_px"].to_numpy(), q["ask_qty"].to_numpy())
    # the first quote read has no predecessor: its 0 is harmless, it is 65 s before times[0]
    return {_ofi_name(w): window_sum(ts, ofi, times, w) for w in OFI_WINDOWS_S}


OFI_NORM_WINDOWS_S = (1, 30)
DEPTH_MEAN_S = 60


@block_group("ofi_norm", [f"s_ofi_norm_{w}s" for w in OFI_NORM_WINDOWS_S])
def _ofi_norm(data, times):
    """Best-level spot OFI over 1 s and 30 s, divided by the mean best-level depth.

    Depth = (bid_qty + ask_qty) / 2, averaged over the quotes of the last 60 s. The ratio
    says how much of the usual queue the flow ate, so it is comparable across calm and
    busy hours.
    """
    q = _quotes(data, "binance_spot", times[0] - 65 * S, times[-1] + S)
    ts = q["ts_local"].to_numpy()
    bq, aq = q["bid_qty"].to_numpy(), q["ask_qty"].to_numpy()
    ofi = l1_ofi(q["bid_px"].to_numpy(), bq, q["ask_px"].to_numpy(), aq)
    depth = _safe_div(window_sum(ts, (bq + aq) / 2, times, DEPTH_MEAN_S),
                      window_sum(ts, np.ones(len(ts)), times, DEPTH_MEAN_S))
    return {f"s_ofi_norm_{w}s": _safe_div(window_sum(ts, ofi, times, w), depth)
            for w in OFI_NORM_WINDOWS_S}


@block_group("quote_rate", ["s_quote_updates_1s"])
def _quote_rate(data, times):
    """Number of spot best-quote updates received in the last second, as log(1 + n)."""
    q = _quotes(data, "binance_spot", times[0] - 2 * S, times[-1] + S)
    ts = q["ts_local"].to_numpy()
    return {"s_quote_updates_1s": np.log1p(window_sum(ts, np.ones(len(ts)), times, 1))}


DECAY_HALF_LIVES_S = (1, 5, 30)
DECAY_PAD_S = 10 * max(DECAY_HALF_LIVES_S)     # older flow has decayed below 2^-10


def _decayed_at_events(ts: np.ndarray, flow: np.ndarray, lam: float, span: float = 50.0) -> np.ndarray:
    """e_k = e_{k-1} * exp(-lam (ts_k - ts_{k-1})) + f_k, vectorised.

    Unrolled, e_k = exp(-lam ts_k) * sum_{j<=k} f_j exp(lam ts_j): a cumsum. exp(lam ts)
    overflows over long spans, so time is cut into chunks of at most `span` decay units
    (exp(50) is safe). Inside a chunk: one cumsum with times measured from the chunk's
    first event. Between chunks: the last value carries over, decayed.
    """
    rel = (ts - ts[0]).astype(float) * lam
    chunk = np.floor(rel / span).astype(np.int64)
    starts = np.flatnonzero(np.r_[True, chunk[1:] != chunk[:-1]])
    ends = np.r_[starts[1:], len(ts)]
    e = np.empty(len(ts))
    carry, t_carry = 0.0, rel[0]
    for a, b in zip(starts, ends):                 # one step per chunk, not per event
        grow = np.exp(rel[a:b] - rel[a])            # one exp per event; 1/grow is the decay
        start = carry * np.exp(t_carry - rel[a])    # what is left of the past at the chunk start
        e[a:b] = (np.cumsum(flow[a:b] * grow) + start) / grow
        carry, t_carry = e[b - 1], rel[b - 1]
    return e


def decayed_sum(ts: np.ndarray, flow: np.ndarray, times: np.ndarray, half_life_s: float) -> np.ndarray:
    """Exponentially decayed sum of a flow, read at each grid time.

    At each event k (arrival ts_k): e_k = e_{k-1} * d^(ts_k - ts_{k-1}) + f_k, e = 0 before
    the first event, d = 0.5 ** (1 / half_life). At grid time t the last e is decayed
    for the time elapsed since its event. Only events with ts <= t count.
    """
    if len(ts) == 0:
        return np.zeros(len(times))
    lam = np.log(2) / (half_life_s * S)
    e = _decayed_at_events(ts, np.asarray(flow, float), lam)
    idx = np.searchsorted(ts, times, side="right") - 1
    out = np.zeros(len(times))
    ok = idx >= 0
    out[ok] = e[idx[ok]] * np.exp(-lam * (times[ok] - ts[idx[ok]]).astype(float))
    return out


@block_group("ofi_decay", [f"s_ofi_decay_{h}s" for h in DECAY_HALF_LIVES_S])
def _ofi_decay(data, times):
    """Best-level spot OFI, exponentially decayed (half-lives 1, 5, 30 s), divided by the
    mean best-level depth of the last 60 s (as s_ofi_norm)."""
    q = _quotes(data, "binance_spot", times[0] - DECAY_PAD_S * S, times[-1] + S)
    ts = q["ts_local"].to_numpy()
    bq, aq = q["bid_qty"].to_numpy(), q["ask_qty"].to_numpy()
    ofi = l1_ofi(q["bid_px"].to_numpy(), bq, q["ask_px"].to_numpy(), aq)
    depth = _safe_div(window_sum(ts, (bq + aq) / 2, times, DEPTH_MEAN_S),
                      window_sum(ts, np.ones(len(ts)), times, DEPTH_MEAN_S))
    return {f"s_ofi_decay_{h}s": _safe_div(decayed_sum(ts, ofi, times, h), depth)
            for h in DECAY_HALF_LIVES_S}


@block_group("flow_decay", [f"s_flow_decay_{h}s" for h in DECAY_HALF_LIVES_S])
def _flow_decay(data, times):
    """Signed spot trade quantity (buyer- minus seller-initiated, BTC), exponentially
    decayed with half-lives 1, 5, 30 s: the 'inventory pressure' of recent takers."""
    tr = io.load(data, "binance_spot", "aggTrade", int(times[0] - DECAY_PAD_S * S), int(times[-1] + S),
                 columns=["qty", "is_buyer_maker"]).to_pandas()
    ts = tr["ts_local"].to_numpy()
    signed = np.where(tr["is_buyer_maker"].to_numpy(), -1.0, 1.0) * tr["qty"].to_numpy()
    return {f"s_flow_decay_{h}s": decayed_sum(ts, signed, times, h) for h in DECAY_HALF_LIVES_S}


LATENCY_MS = (0, 10, 50, 100, 150, 200, 250, 300, 500, 1000)


def _lat_name(h, ms):
    return f"y_{h}_lat{ms}ms"


@block_group("latency_targets", [_lat_name(h, ms) for h in HORIZONS for ms in LATENCY_MS])
def _latency_targets(data, times):
    """Targets for an order that reaches the exchange L ms after the decision at t:
    the spot mid move from t + L to t + L + h, in bp (both mids as seen on arrival).
    Only for studying latency: these are labels, never features."""
    end = times[-1] + (max(HORIZONS) + 2) * S
    q = _quotes(data, "binance_spot", times[0] - 2 * S, end)
    ts = q["ts_local"].to_numpy()
    lmid = np.log((q["bid_px"].to_numpy() + q["ask_px"].to_numpy()) / 2)
    out = {}
    for ms in LATENCY_MS:
        start = asof(ts, lmid, times + ms * 1000)
        for h in HORIZONS:
            out[_lat_name(h, ms)] = (asof(ts, lmid, times + ms * 1000 + h * S) - start) * 1e4
    return out


BOOK_LEVELS = 10
SNAPSHOT_EVERY_S = 600


@block_group("book_slope", ["s_slope_imb", "s_slope_log"])
def _book_slope(data, times):
    """Idea 5: slope of the spot book over 10 levels.

    Per side: slope = quantity on levels 1..10 / distance in bp from the mid to level 10
    (BTC per bp: how much size a move of one bp eats). Features:
        s_slope_imb  log(bid slope) - log(ask slope)   (> 0: thicker bid side)
        s_slope_log  mean of the two log slopes          (overall depth)
    NaN while the rebuilt book is not valid. The rebuild starts 11 minutes before the
    hour, so a REST snapshot (every 10 min) has arrived before the first t.
    """
    start = times[0] - (SNAPSHOT_EVERY_S + 60) * S
    book, _ = build_book(data, "binance_spot", int(start), int(times[-1] + S), levels=BOOK_LEVELS,
                         sample_times=times)
    nan = np.full(len(times), np.nan)
    if book.empty:
        return {"s_slope_imb": nan, "s_slope_log": nan.copy()}
    L = BOOK_LEVELS
    bp = book[[f"bid_px_{i}" for i in range(1, L + 1)]].to_numpy()
    ap = book[[f"ask_px_{i}" for i in range(1, L + 1)]].to_numpy()
    bq = book[[f"bid_qty_{i}" for i in range(1, L + 1)]].to_numpy()
    aq = book[[f"ask_qty_{i}" for i in range(1, L + 1)]].to_numpy()
    mid = (bp[:, 0] + ap[:, 0]) / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        slope_b = bq.sum(axis=1) / ((mid - bp[:, -1]) / mid * 1e4)
        slope_a = aq.sum(axis=1) / ((ap[:, -1] - mid) / mid * 1e4)
        lb, la = np.log(slope_b), np.log(slope_a)
    ok = book["book_valid"].to_numpy() & np.isfinite(lb) & np.isfinite(la)
    imb = np.where(ok, lb - la, np.nan)
    lvl = np.where(ok, (lb + la) / 2, np.nan)
    ts = book["ts_local"].to_numpy()
    return {"s_slope_imb": asof(ts, imb, times), "s_slope_log": asof(ts, lvl, times)}


# ---------------------------------------------------------------- grid features

BASIS_WINDOWS_S = (300, 1800)


@grid_feature("basis", [f"basis_{k}_{w // 60}m" for w in BASIS_WINDOWS_S for k in ("dev", "z")],
              needs=["s_log_mid", "p_log_mid", "s_age", "p_age"], history_s=max(BASIS_WINDOWS_S))
def _basis(t):
    """Idea 1: perp-spot basis (bp) against its own moving average over 5 and 30 min.

    dev = basis - mean of the last W seconds; z = dev / std of the last W seconds.
    Basis is NaN where a quote is older than 2 s; the window needs half its seconds.
    """
    fresh = (t["s_age"] <= 2) & (t["p_age"] <= 2)
    basis = ((t["p_log_mid"] - t["s_log_mid"]) * 1e4).where(fresh)
    out = {}
    for w in BASIS_WINDOWS_S:
        roll = basis.rolling(w, min_periods=w // 2)
        dev = basis - roll.mean()
        out[f"basis_dev_{w // 60}m"] = dev.to_numpy()
        out[f"basis_z_{w // 60}m"] = (dev / roll.std()).to_numpy()
    return out


@grid_feature("basis_ema", [f"basis_ema{k}_{w // 60}m" for w in BASIS_WINDOWS_S for k in ("dev", "z")],
              needs=["s_log_mid", "p_log_mid", "s_age", "p_age"], history_s=max(BASIS_WINDOWS_S))
def _basis_ema(t):
    """Idea 1 with exponential instead of simple averages (half-life = W / 2).

    dev = basis - EMA(basis); z = dev / sqrt(EMA(dev^2)), the EMA computed up to the
    previous second so that today's deviation does not shrink its own scale.
    """
    fresh = (t["s_age"] <= 2) & (t["p_age"] <= 2)
    basis = ((t["p_log_mid"] - t["s_log_mid"]) * 1e4).where(fresh)
    out = {}
    for w in BASIS_WINDOWS_S:
        hl = w / 2
        mean = basis.ewm(halflife=hl, min_periods=w // 2, ignore_na=True).mean()
        dev = basis - mean
        scale = np.sqrt((dev ** 2).ewm(halflife=hl, min_periods=w // 2, ignore_na=True).mean().shift(1))
        out[f"basis_emadev_{w // 60}m"] = dev.to_numpy()
        out[f"basis_emaz_{w // 60}m"] = (dev / scale).to_numpy()
    return out


@grid_feature("past_return", ["s_ret_60s"], needs=["s_log_mid"], history_s=60)
def _past_return(t):
    """Idea 2 (first half): spot mid log return over the last 60 s, in bp."""
    return {"s_ret_60s": ((t["s_log_mid"] - t["s_log_mid"].shift(60)) * 1e4).to_numpy()}


# ---------------------------------------------------------------- building a table

def column_owner() -> dict[str, tuple[str, str]]:
    """column -> ("block" | "grid", group name)."""
    own = {}
    for g in BLOCK_GROUPS.values():
        own.update({c: ("block", g.name) for c in g.columns})
    for g in GRID_FEATURES.values():
        own.update({c: ("grid", g.name) for c in g.columns})
    return own


def _block(data, group: BlockGroup, hour_start: int, cache_dir: Path | None, log) -> pd.DataFrame:
    times = np.arange(hour_start, hour_start + HOUR, S, dtype=np.int64)
    stamp = pd.Timestamp(hour_start, unit="us", tz="UTC").strftime("%Y%m%dT%H")
    path = cache_dir / f"{group.name}_{group.version}" / f"{stamp}.parquet" if cache_dir else None
    if path is not None and path.exists():
        return pd.read_parquet(path)
    t0 = time.time()
    try:
        cols = group.func(data, times)
    except FileNotFoundError:
        raise
    except ValueError as err:              # e.g. no rows at all in this hour
        log(f"  {group.name} {stamp}: no data ({err})")
        cols = {c: np.full(len(times), np.nan) for c in group.columns}
    frame = pd.DataFrame({"t": times, **{c: np.asarray(cols[c], float) for c in group.columns}})
    # do not cache an hour that may still be filling up (the collector is still running)
    if path is not None and hour_start + 2 * HOUR < int(time.time() * 1e6):
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
    log(f"  {group.name} {stamp}: computed in {time.time() - t0:.1f} s")
    return frame


def build_table(data, start, end, columns, cache_dir=None, log=print) -> pd.DataFrame:
    """1 s table from start (incl.) to end (excl.) with the requested feature columns.

    The base group (targets, ages, mids) is always included.
    """
    start, end = io.to_us(start) if isinstance(start, str) else start, \
        io.to_us(end) if isinstance(end, str) else end
    own = column_owner()
    unknown = [c for c in columns if c not in own]
    if unknown:
        raise KeyError(f"unknown feature columns: {unknown}")
    grids = sorted({own[c][1] for c in columns if own[c][0] == "grid"})
    needed = set(BLOCK_GROUPS["base"].columns)
    needed |= {c for c in columns if own[c][0] == "block"}
    for g in grids:
        needed |= set(GRID_FEATURES[g].needs)
    blocks = ["base"] + sorted({own[c][1] for c in needed if own[c][1] != "base"})
    history = max([0] + [GRID_FEATURES[g].history_s for g in grids])
    first = (start - history * S) // HOUR * HOUR
    hours = range(first, end, HOUR)
    cache = Path(cache_dir) if cache_dir else None
    log(f"groups {', '.join(blocks)}: {len(hours)} hours")
    parts = {name: [] for name in blocks}
    try:
        for h in hours:                          # hour by hour, so the groups share their reads
            _HOUR["start"] = h
            for name in blocks:
                parts[name].append(_block(data, BLOCK_GROUPS[name], h, cache, log))
    finally:
        _HOUR["start"] = None
        _QUOTE_MEMO.clear()
    table = None
    for name in blocks:
        part = pd.concat(parts[name], ignore_index=True)
        table = part if table is None else table.merge(part, on="t", how="left")
    for g in grids:
        for c, v in GRID_FEATURES[g].func(table).items():
            table[c] = v
    table = table.loc[(table["t"] >= start) & (table["t"] < end)].reset_index(drop=True)
    keep = ["t"] + list(BLOCK_GROUPS["base"].columns) + [c for c in columns
                                                         if c not in BLOCK_GROUPS["base"].columns]
    return table[keep]
