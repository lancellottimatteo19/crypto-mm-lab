"""Recorder for Deribit BTC options (service raven-deribit).

Runs as its own service, next to the Binance and venues collectors, so a problem here
never touches their data. It reuses the Binance collector's building blocks (Parquet
writing, duplicate filter, health counters, CSV logs) from collector.py.

Built for a volatility study (implied vs realised): an implied-volatility surface every
second, the option trades, the BTC index and the DVOL index. Public data only, no account.

WHAT IS STORED (venue=deribit, one table per stream)
    opt_ticker   one row per option ticker update (Deribit sends at most one per second
                 per option): best bid/ask, bid/ask/mark implied vol, greeks, the
                 underlying price used for the vol, open interest. Deribit's incremental
                 channel sends only the fields that changed; we merge them, so every row
                 is complete and needs no filling when read.
    opt_mark     mark price and mark implied vol of the WHOLE chain, written every
                 `mark_every_s` seconds (a light backup surface, all strikes).
    opt_trade    every option trade: price, size (BTC), taker side, trade implied vol.
    index        the Deribit BTC/USD price index (what options settle on).
    dvol         the DVOL index (30-day implied volatility of BTC, in vol points).
    instruments  the list of BTC options (strike, expiry, call/put), saved once a day.

Option prices (bid, ask, mark, trade price) are in BTC, as Deribit quotes them;
multiply by the underlying price for USD. Sizes are in BTC.

Every row has `ts_local` (arrival time on our server, microseconds UTC) and `ts_exchange`
(Deribit's own timestamp, microseconds UTC). `symbol` is the instrument name, e.g.
BTC-27MAR26-100000-C.

USAGE
    python deribit_options.py --config deribit.yaml
"""
from __future__ import annotations

from math import erf, log, sqrt

import pyarrow as pa

import collector as base   # the Binance collector: Parquet sink, Dedupe, Stats, CsvLog...
from collector import COMMON, F64, I64, ms_to_us

VENUE = "deribit"
STR, BOOL = pa.string(), pa.bool_()

# ============================================================================ table schemas
SCHEMAS = {
    "opt_ticker": pa.schema(COMMON + [
        ("update", STR),              # "snapshot" (full ticker) or "change" (merged)
        ("state", STR),               # open / closed / ...
        ("bid_px", F64), ("bid_qty", F64), ("ask_px", F64), ("ask_qty", F64),
        ("mark_px", F64), ("last_px", F64),
        ("bid_iv", F64), ("ask_iv", F64), ("mark_iv", F64),          # in % (50.0 = 50 %)
        ("delta", F64), ("gamma", F64), ("vega", F64), ("theta", F64), ("rho", F64),
        ("underlying_px", F64), ("underlying_index", STR),           # future (or index) used for the vol
        ("index_px", F64), ("interest_rate", F64), ("open_interest", F64),
        ("est_delivery_px", F64)]),
    "opt_mark": pa.schema(COMMON + [("mark_px", F64), ("mark_iv", F64)]),
    "opt_trade": pa.schema(COMMON + [
        ("trade_id", STR), ("trade_seq", I64), ("price", F64), ("qty", F64),
        ("taker_side", STR), ("iv", F64), ("mark_px", F64), ("index_px", F64),
        ("block_trade", BOOL), ("liquidation", STR)]),
    "index": pa.schema(COMMON + [("price", F64)]),
    "dvol": pa.schema(COMMON + [("dvol", F64)]),
    "instruments": pa.schema(COMMON + [
        ("option_type", STR), ("strike", F64), ("expiry_ts", I64), ("creation_ts", I64),
        ("tick_size", F64), ("contract_size", F64), ("min_trade_amount", F64),
        ("is_active", BOOL)]),
}
# make them known to the shared Parquet writer, and mark the rare streams as quiet
base.SCHEMAS.update(SCHEMAS)
base.SPARSE_STREAMS.update({"opt_trade", "instruments", "opt_mark"})


def _f(v):
    return None if v is None else float(v)


# ============================================================================ parsing
# Fields of the ticker that we keep: Deribit name -> our column name.
TICKER_FIELDS = {
    "state": "state", "best_bid_price": "bid_px", "best_bid_amount": "bid_qty",
    "best_ask_price": "ask_px", "best_ask_amount": "ask_qty", "mark_price": "mark_px",
    "last_price": "last_px", "bid_iv": "bid_iv", "ask_iv": "ask_iv", "mark_iv": "mark_iv",
    "underlying_price": "underlying_px", "underlying_index": "underlying_index",
    "index_price": "index_px", "interest_rate": "interest_rate",
    "open_interest": "open_interest", "estimated_delivery_price": "est_delivery_px",
}
GREEKS = ("delta", "gamma", "vega", "theta", "rho")
TEXT_COLUMNS = {"state", "underlying_index"}


class TickerBook:
    """The latest full ticker of every option, rebuilt from Deribit's incremental channel.

    The first message after subscribing is the full ticker ("snapshot"); the next ones
    hold only the fields that changed ("change"). We keep the full picture per option and
    turn every message into a complete row.
    """

    def __init__(self):
        self.state: dict[str, dict] = {}

    def forget(self, instrument: str) -> None:
        """Called on (re)subscribe: the next message must be a fresh snapshot."""
        self.state.pop(instrument, None)

    def apply(self, d: dict) -> tuple[dict, tuple]:
        """One ticker message -> (row fields, duplicate key)."""
        name = d["instrument_name"]
        # The docs say `type` may be missing: then the first message we see is the snapshot.
        kind = d.get("type") or ("change" if name in self.state else "snapshot")
        cur = {} if kind == "snapshot" else self.state.setdefault(name, {})
        for src, dst in TICKER_FIELDS.items():
            if src in d:
                v = d[src]
                cur[dst] = v if dst in TEXT_COLUMNS or v is None else float(v)
        for g in GREEKS:
            if g in d.get("greeks", {}):
                cur[g] = _f(d["greeks"][g])
        self.state[name] = cur
        ts = ms_to_us(d["timestamp"])
        return {"ts_exchange": ts, "symbol": name, "update": kind} | cur, (name, ts)


def parse_trades(data: list) -> list[tuple[str, dict, object]]:
    """trades.option.BTC.* : a list of trades of any option (legs of combos included)."""
    out = []
    for t in data:
        out.append(("opt_trade", {
            "ts_exchange": ms_to_us(t["timestamp"]), "symbol": t["instrument_name"],
            "trade_id": str(t["trade_id"]), "trade_seq": t.get("trade_seq"),
            "price": _f(t["price"]), "qty": _f(t["amount"]),
            "taker_side": t.get("direction"), "iv": _f(t.get("iv")),
            "mark_px": _f(t.get("mark_price")), "index_px": _f(t.get("index_price")),
            "block_trade": bool(t.get("block_trade_id")), "liquidation": t.get("liquidation"),
        }, str(t["trade_id"])))
    return out


def parse_marks(data: list) -> dict[str, tuple[int, float, float]]:
    """markprice.options.btc_usd : the whole chain -> {instrument: (ts_us, mark_px, mark_iv)}."""
    return {m["instrument_name"]: (ms_to_us(m["timestamp"]), float(m["mark_price"]), float(m["iv"]))
            for m in data}


def parse_index(d: dict) -> tuple[str, dict, object]:
    """deribit_price_index.btc_usd"""
    ts = ms_to_us(d["timestamp"])
    return "index", {"ts_exchange": ts, "symbol": d.get("index_name", "btc_usd"),
                     "price": float(d["price"])}, ts


def parse_dvol(d: dict) -> tuple[str, dict, object]:
    """deribit_volatility_index.btc_usd"""
    ts = ms_to_us(d["timestamp"])
    return "dvol", {"ts_exchange": ts, "symbol": d.get("index_name", "btc_usd"),
                    "dvol": float(d["volatility"])}, ts


def parse_instrument(i: dict) -> dict:
    """One entry of public/get_instruments -> row fields."""
    return {"ts_exchange": None, "symbol": i["instrument_name"], "option_type": i.get("option_type"),
            "strike": _f(i.get("strike")), "expiry_ts": ms_to_us(i.get("expiration_timestamp")),
            "creation_ts": ms_to_us(i.get("creation_timestamp")), "tick_size": _f(i.get("tick_size")),
            "contract_size": _f(i.get("contract_size")),
            "min_trade_amount": _f(i.get("min_trade_amount")), "is_active": i.get("is_active")}


# ============================================================================ which strikes to record
US_PER_YEAR = 365 * 24 * 3600 * 1_000_000


def forward_delta(forward: float, strike: float, years: float, vol: float, is_call: bool) -> float:
    """Black-76 delta of an option on the forward (no discounting; rates are ~0 on Deribit).

    Used only to CHOOSE strikes, so small differences with Deribit's own delta (which
    also accounts for the premium being paid in BTC) do not matter.
    """
    if years <= 0 or vol <= 0:
        itm = forward > strike if is_call else forward < strike
        return (1.0 if itm else 0.0) * (1 if is_call else -1)
    d1 = (log(forward / strike) + 0.5 * vol * vol * years) / (vol * sqrt(years))
    n = 0.5 * (1 + erf(d1 / sqrt(2)))
    return n if is_call else n - 1


def select_strikes(instruments: dict[str, dict], marks: dict[str, tuple], forwards: dict[int, float],
                   index_px: float, now_us: int, max_days: float, delta_min: float,
                   delta_max: float) -> set[str]:
    """Options with expiry within `max_days` and delta_min <= |delta| <= delta_max.

    instruments: {name: row of the instruments table}
    marks:       {name: (ts, mark_px, mark_iv)} from the whole-chain mark channel
    forwards:    {expiry_ts: underlying price of that expiry}, from tickers already received;
                 when missing, the index price is used (close enough to choose strikes).
    """
    chosen = set()
    for name, info in instruments.items():
        expiry, strike = info.get("expiry_ts"), info.get("strike")
        if not expiry or not strike or name not in marks:
            continue
        years = (expiry - now_us) / US_PER_YEAR
        if years <= 0 or years * 365 > max_days:
            continue
        iv = marks[name][2]
        iv = iv / 100 if iv > 5 else iv        # accept both 0.5 and 50 for 50 %
        fwd = forwards.get(expiry) or index_px
        delta = forward_delta(fwd, strike, years, iv, info.get("option_type") == "call")
        if delta_min <= abs(delta) <= delta_max:
            chosen.add(name)
    return chosen
