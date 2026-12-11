"""Data-quality checks for the collector output (coverage, gaps, ids, latency, book).

Usage (from the repository root, with src on the path):
    python -m raven.quality --data <data_dir> --logs <log_dir> [--start ..] [--end ..]
                            [--json out.json] [--md out.md]

<data_dir>/venue=V/stream=S/date=D/hour=H/*.parquet   (part files or compact.parquet)
<log_dir>/{connections,health,clock}.csv

Read-only. All timestamps are integer microseconds since epoch (UTC).
Duplicates are counted on the raw rows (no dedupe), so this also checks the collector.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import io
from .book import build_book, validity_summary

# Expected message cadence -> a gap above this (seconds) in ts_local is reported.
GAP_THRESHOLD_S = {
    "bookTicker": 2.0,
    "depth": 1.0,          # @100ms stream
    "markPrice": 3.0,      # @1s stream
    "aggTrade": 30.0,      # trades can pause naturally; only long gaps are suspicious
    "depth_snapshot": 900.0,
    "forceOrder": None,    # sparse by nature
}
# Columns used as the unique id of a message (None = no natural id).
ID_COL = {
    "bookTicker": "update_id",
    "aggTrade": "agg_id",
    "depth": "final_update_id",
    "markPrice": "ts_exchange",
    "depth_snapshot": None,
    "forceOrder": None,
}


# --------------------------------------------------------------------------- loading
def list_streams(data_dir: Path) -> list[tuple[str, str]]:
    out = []
    for v in sorted(Path(data_dir).glob("venue=*")):
        for st in sorted(v.glob("stream=*")):
            out.append((v.name.split("=", 1)[1], st.name.split("=", 1)[1]))
    return out


def load(data_dir: Path, venue: str, stream: str, start=None, end=None) -> pd.DataFrame:
    """Raw rows (no dedupe) without the list columns, sorted by ts_local."""
    folder = Path(data_dir) / f"venue={venue}" / f"stream={stream}"
    files = sorted(folder.glob("date=*/hour=*/*.parquet"))
    if not files:
        return pd.DataFrame()
    schema = pq.read_schema(files[0])
    cols = [f.name for f in schema if not str(f.type).startswith("list")
            and f.name not in ("venue", "symbol")]
    return io.load(data_dir, venue, stream, start, end, columns=cols, dedupe=False).to_pandas()


def load_logs(log_dir: Path | None) -> dict[str, pd.DataFrame]:
    logs = {}
    for name in ("connections", "health", "clock"):
        p = Path(log_dir) / f"{name}.csv" if log_dir else Path("__none__")
        logs[name] = pd.read_csv(p) if p.exists() else pd.DataFrame()
    for df in logs.values():
        if "ts_utc" in df:
            df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True, format="ISO8601")
    return logs


# --------------------------------------------------------------------------- helpers
def us_to_dt(us) -> pd.Timestamp:
    return pd.to_datetime(us, unit="us", utc=True)


def q(series: pd.Series, qs=(0.0, 0.01, 0.5, 0.99, 0.999, 1.0)) -> dict:
    s = series.dropna()
    if s.empty:
        return {}
    return {f"p{int(x * 1000) / 10:g}": round(float(s.quantile(x)), 3) for x in qs}


def gap_report(ts_us: pd.Series, threshold_s: float | None, closes: pd.Series | None) -> dict:
    d = ts_us.diff().iloc[1:] / 1e6
    out = {"median_interval_s": round(float(d.median()), 4) if len(d) else None,
           "max_interval_s": round(float(d.max()), 3) if len(d) else None}
    if threshold_s is None or d.empty:
        return out
    big = d[d > threshold_s]
    gaps = []
    for idx, secs in big.sort_values(ascending=False).items():
        start, end = int(ts_us.iloc[idx - 1]), int(ts_us.iloc[idx])
        near_close = False
        if closes is not None and len(closes):
            near_close = bool(((closes >= us_to_dt(start) - pd.Timedelta(seconds=5)) &
                               (closes <= us_to_dt(end) + pd.Timedelta(seconds=5))).any())
        gaps.append({"from": str(us_to_dt(start)), "to": str(us_to_dt(end)),
                     "seconds": round(float(secs), 2), "during_reconnect": near_close})
    out.update({"gap_threshold_s": threshold_s, "n_gaps": len(gaps),
                "total_gap_s": round(float(big.sum()), 1), "gaps_top10": gaps[:10]})
    return out


def latency(df: pd.DataFrame, clock: pd.DataFrame) -> dict:
    """ts_local - ts_exchange in ms, raw and corrected with the clock offset log."""
    if "ts_exchange" not in df or df["ts_exchange"].isna().all():
        return {"note": "no ts_exchange in this stream"}
    x = df[["ts_local", "ts_exchange"]].dropna()
    raw = (x["ts_local"] - x["ts_exchange"]) / 1e3
    out = {"raw_ms": q(raw)}
    if not clock.empty:
        # long round trips give noisy offsets: keep only the fastest 20% of samples
        c = clock[clock["rtt_us"] <= clock["rtt_us"].quantile(0.2)]
        c = c[["local_after_us", "offset_us"]].sort_values("local_after_us")
        m = pd.merge_asof(x.sort_values("ts_local"), c, left_on="ts_local",
                          right_on="local_after_us", direction="nearest")
        # offset = server - local  ->  exchange time in local clock = ts_exchange - offset
        corr = (m["ts_local"] - m["ts_exchange"] + m["offset_us"]) / 1e3
        out["clock_corrected_ms"] = q(corr)
        out["negative_corrected_pct"] = round(float((corr < 0).mean() * 100), 3)
    out["late_over_1s_pct"] = round(float((raw > 1000).mean() * 100), 3)
    out["late_over_5s_pct"] = round(float((raw > 5000).mean() * 100), 3)
    return out


def id_checks(df: pd.DataFrame, stream: str) -> dict:
    col = ID_COL.get(stream)
    if col is None or col not in df:
        return {}
    ids = df[col]
    d = ids.diff().iloc[1:]
    out = {"duplicates": int(ids.duplicated().sum()),
           "out_of_order": int((d <= 0).sum())}
    if stream == "aggTrade":
        jumps = d[d > 1]
        out.update({"missing_ids": int((jumps - 1).sum()), "n_holes": int(len(jumps)),
                    "biggest_hole": int(jumps.max()) if len(jumps) else 0})
        # trade ids inside aggTrades must chain too
        ft = df["first_trade_id"].iloc[1:].to_numpy()
        lt = df["last_trade_id"].iloc[:-1].to_numpy()
        out["trade_id_breaks"] = int((ft != lt + 1).sum())
        out["holes_top5"] = _holes(df, col, jumps)
    elif stream == "depth":
        U = df["first_update_id"].iloc[1:].to_numpy()
        u_prev = df["final_update_id"].iloc[:-1].to_numpy()
        if df["prev_final_update_id"].notna().any():  # futures: pu must equal previous u
            pu = df["prev_final_update_id"].iloc[1:].to_numpy()
            breaks = pu != u_prev
            out["rule"] = "pu == previous u (futures)"
        else:  # spot: U must equal previous u + 1
            breaks = U != u_prev + 1
            out["rule"] = "U == previous u + 1 (spot)"
        out["sequence_breaks"] = int(breaks.sum())
        idx = np.flatnonzero(breaks) + 1
        out["breaks_top5"] = [{"at": str(us_to_dt(df["ts_local"].iloc[i])),
                               "prev_u": int(df["final_update_id"].iloc[i - 1]),
                               "U": int(df["first_update_id"].iloc[i]),
                               "conn_before": df["conn_id"].iloc[i - 1],
                               "conn_after": df["conn_id"].iloc[i]} for i in idx[:5]]
    elif stream == "bookTicker":
        out["note"] = "update_id gaps are normal (it counts every book update, not only top-of-book)"
        out["median_id_step"] = float(d.median()) if len(d) else None
    return out


def _holes(df, col, jumps):
    res = []
    for i in jumps.sort_values(ascending=False).index[:5]:
        res.append({"at": str(us_to_dt(df["ts_local"].iloc[i])), "missing": int(jumps[i] - 1),
                    "conn_before": df["conn_id"].iloc[i - 1], "conn_after": df["conn_id"].iloc[i]})
    return res


def book_checks(df: pd.DataFrame) -> dict:
    spread = df["ask_px"] - df["bid_px"]
    mid = (df["ask_px"] + df["bid_px"]) / 2
    bps = spread / mid * 1e4
    return {"crossed(bid>ask)": int((spread < 0).sum()),
            "locked(bid==ask)": int((spread == 0).sum()),
            "nonpositive_px": int(((df["bid_px"] <= 0) | (df["ask_px"] <= 0)).sum()),
            "nonpositive_qty": int(((df["bid_qty"] <= 0) | (df["ask_qty"] <= 0)).sum()),
            "spread_usd": q(spread), "spread_bps": q(bps),
            "mid_range": [round(float(mid.min()), 2), round(float(mid.max()), 2)]}


def trade_checks(df: pd.DataFrame) -> dict:
    out = {"nonpositive_px": int((df["price"] <= 0).sum()),
           "nonpositive_qty": int((df["qty"] <= 0).sum()),
           "buyer_maker_pct": round(float(df["is_buyer_maker"].mean() * 100), 1),
           "price_range": [float(df["price"].min()), float(df["price"].max())]}
    r = np.log(df["price"]).diff().abs() * 1e4
    out["max_tick_jump_bps"] = round(float(r.max()), 2)
    return out


def snapshot_sync(depth: pd.DataFrame, snaps: pd.DataFrame) -> dict:
    """Can each REST snapshot be bridged onto the diff-depth stream?"""
    if depth.empty or snaps.empty:
        return {}
    futures = depth["prev_final_update_id"].notna().any()
    ok = 0
    for _, s in snaps.iterrows():
        L = s["last_update_id"]
        if futures:  # Binance futures: first event to apply has U <= L <= u
            after = depth[depth["final_update_id"] >= L]
            lo = L
        else:        # Binance spot: first event to apply has U <= L+1 <= u
            after = depth[depth["final_update_id"] > L]
            lo = L + 1
        if after.empty:
            continue
        e = after.iloc[0]
        ok += bool(e["first_update_id"] <= lo <= e["final_update_id"])
    return {"snapshots": len(snaps), "bridgeable": ok,
            "snapshot_fetch_ms": q((snaps["ts_local"] - snaps["ts_request"]) / 1e3)}


# --------------------------------------------------------------------------- main
def check_stream(data_dir, venue, stream, logs, start=None, end=None) -> dict:
    df = load(data_dir, venue, stream, start, end)
    if df.empty:
        return {"rows": 0}
    closes = logs["connections"]
    closes = closes.loc[closes["event"] == "close", "ts_utc"] if not closes.empty else None
    r = {"rows": len(df),
         "start": str(us_to_dt(df["ts_local"].iloc[0])), "end": str(us_to_dt(df["ts_local"].iloc[-1]))}
    span = (df["ts_local"].iloc[-1] - df["ts_local"].iloc[0]) / 1e6
    r["hours"] = round(span / 3600, 2)
    r["rows_per_s"] = round(len(df) / span, 2) if span else None
    r["conn_ids"] = df["conn_id"].value_counts().to_dict()
    nulls = df.isna().sum()
    r["nulls"] = {k: int(v) for k, v in nulls[nulls > 0].items()}
    r["exact_duplicate_rows"] = int(df.drop(columns=["ts_local", "conn_id"]).duplicated().sum())
    r["gaps"] = gap_report(df["ts_local"], GAP_THRESHOLD_S.get(stream), closes)
    r["ids"] = id_checks(df, stream)
    r["latency"] = latency(df, logs["clock"])
    if stream == "bookTicker":
        r["book"] = book_checks(df)
    if stream == "aggTrade":
        r["trades"] = trade_checks(df)
    if stream == "depth_snapshot":
        r["sync"] = snapshot_sync(load(data_dir, venue, "depth", start, end), df)
    if stream == "markPrice":
        r["mark"] = {"mark_minus_index_bps": q((df["mark_px"] / df["index_px"] - 1) * 1e4),
                     "funding_rate_unique": sorted(df["funding_rate"].unique().tolist())[:5]}
    if stream == "forceOrder":
        r["liquidations"] = {"count": len(df), "by_side": df["side"].value_counts().to_dict(),
                             "notional_usd": round(float((df["avg_price"] * df["cum_filled_qty"]).sum()), 0)}
    h = logs["health"]
    if not h.empty:
        hh = h[(h["venue"] == venue) & (h["stream"] == stream)]
        if len(hh):
            last = hh.iloc[-1]
            r["health_log"] = {"total_counted": int(last["total"]), "dupes_dropped": int(last["dupes"]),
                               "minutes_with_zero_msgs": int((hh["msgs_last_min"] == 0).sum()),
                               "last_line": str(last["ts_utc"])}
    return r


def log_summary(logs) -> dict:
    out = {}
    c = logs["connections"]
    if not c.empty:
        closes = c[c["event"] == "close"]
        out["connections"] = {
            "opens": int((c["event"] == "open").sum()), "closes": len(closes),
            "closes_by_feed": closes["feed"].value_counts().to_dict(),
            "close_reasons": closes["detail"].str.replace(r" after \d+s", "", regex=True)
                                              .str.slice(0, 80).value_counts().to_dict()}
        # downtime per feed = time between close and next open on that feed
        down = {}
        for feed, g in c.sort_values("ts_utc").groupby("feed"):
            t, ev = g["ts_utc"].tolist(), g["event"].tolist()
            s = 0.0
            for i in range(len(ev) - 1):
                if ev[i] == "close" and ev[i + 1] == "open":
                    s += (t[i + 1] - t[i]).total_seconds()
            down[feed] = round(s, 1)
        out["connections"]["downtime_s_by_feed"] = down
    k = logs["clock"]
    if not k.empty:
        out["clock"] = {"samples": len(k), "offset_ms": q(k["offset_us"] / 1e3),
                        "rtt_ms": q(k["rtt_us"] / 1e3),
                        "offset_ms_fast_samples": q(k.loc[k["rtt_us"] <= k["rtt_us"].quantile(0.2), "offset_us"] / 1e3),
                        "offset_drift_ms": round(float((k["offset_us"].iloc[-1] - k["offset_us"].iloc[0]) / 1e3), 2)}
    return out


def book_report(data_dir, venue, start=None, end=None) -> dict:
    """Rebuild the book and report how much time it was unusable."""
    try:
        book, st = build_book(data_dir, venue, start, end)
    except FileNotFoundError:
        return {}
    out = {k: v for k, v in vars(st).items() if k != "break_times"}
    out["break_times"] = [str(us_to_dt(t)) for t in st.break_times]
    out.update(validity_summary(book))
    return out


def run(data_dir, log_dir=None, start=None, end=None) -> dict:
    logs = load_logs(log_dir)
    report = {"data_dir": str(data_dir), "start": start, "end": end,
              "logs": log_summary(logs), "streams": {}, "book": {}}
    for venue, stream in list_streams(data_dir):
        report["streams"][f"{venue}/{stream}"] = check_stream(data_dir, venue, stream, logs, start, end)
    for venue in sorted({v for v, _ in list_streams(data_dir)}):
        report["book"][venue] = book_report(data_dir, venue, start, end)
    return report


def to_markdown(r: dict) -> str:
    """Short tables for the README: coverage, gaps, latency, book validity."""
    L = ["| Stream | Rows | Hours | Rows/s | Gaps > threshold | Total gap s | Duplicates | Id problems |",
         "|---|---:|---:|---:|---:|---:|---:|---|"]
    for k, v in r["streams"].items():
        if not v.get("rows"):
            continue
        ids = v.get("ids", {})
        prob = []
        if ids.get("missing_ids"):
            prob.append(f"{ids['missing_ids']} missing")
        if ids.get("sequence_breaks"):
            prob.append(f"{ids['sequence_breaks']} seq. breaks")
        if ids.get("out_of_order"):
            prob.append(f"{ids['out_of_order']} out of order")
        g = v["gaps"]
        L.append(f"| {k} | {v['rows']:,} | {v['hours']} | {v['rows_per_s']} | {g.get('n_gaps', '-')} | "
                 f"{g.get('total_gap_s', '-')} | {ids.get('duplicates', v['exact_duplicate_rows'])} | "
                 f"{', '.join(prob) or 'none'} |")
    L += ["", "Arrival delay `ts_local - ts_exchange` (ms, raw clocks):", "",
          "| Stream | p1 | p50 | p99 | p99.9 | max | > 1 s | > 5 s |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, v in r["streams"].items():
        lat = v.get("latency", {})
        raw = lat.get("raw_ms")
        if raw:
            L.append(f"| {k} | {raw['p1']:.0f} | {raw['p50']:.0f} | {raw['p99']:.0f} | {raw['p99.9']:.0f} | "
                     f"{raw['p100']:.0f} | {lat['late_over_1s_pct']}% | {lat['late_over_5s_pct']}% |")
    L += ["", "Order book rebuilt from snapshots + diffs:", "",
          "| Market | Seq. breaks | Resyncs | Invalid time | Invalid % | Longest invalid s | Crossed rows |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for k, b in r["book"].items():
        if b:
            L.append(f"| {k} | {b['breaks']} | {b['resyncs']} | {b['invalid_seconds']} s | {b['invalid_pct']}% | "
                     f"{b['longest_invalid_s']} | {b['crossed_rows']} |")
    c = r["logs"].get("connections")
    if c:
        L += ["", f"Connections: {c['opens']} opens, {c['closes']} closes, by feed {c['closes_by_feed']}, "
                  f"downtime s by feed {c['downtime_s_by_feed']}."]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--logs", type=Path)
    ap.add_argument("--start", help="UTC, e.g. '2026-11-30 13:00' (ts_local, included)")
    ap.add_argument("--end", help="UTC (excluded)")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--md", type=Path)
    a = ap.parse_args()
    report = run(a.data, a.logs, a.start, a.end)
    text = json.dumps(report, indent=2, default=str)
    if a.json:
        a.json.write_text(text, encoding="utf-8")
    md = to_markdown(report)
    if a.md:
        a.md.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
