"""Does the Base AMM (cbBTC-USDC) lead Binance spot, or follow it?

python scripts/study_amm_lead_lag.py <data> <out_folder> <cache_folder> [start end]

On the 1 s grid (as of arrival, ts_local), for each AMM pool with enough swaps:
  gap      AMM price - Binance spot mid, in bp, minus its mean over the previous 30 min,
           used only where the last swap is at most 10 s old
  flow     signed USDC volume of AMM swaps in the last 30 s (taker buys +)
Questions, each answered with a correlation and a HAC t statistic (Newey-West, 600 s):
  A  does the gap predict the Binance move over the next 5 / 30 s?  (AMM leads)
  B  does the past Binance move predict the next AMM price change?  (AMM follows)
  C  cross-correlation of 5 s returns, Binance at t vs AMM at t + k, k = -30..30 s
  D  does the AMM swap flow predict the Binance move?
Also: delay of swaps (ts_local - block time). Exploratory, no model is fitted.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from raven import feature_lib as fl  # noqa: E402
from raven import io  # noqa: E402
from raven.features import S, asof, window_sum  # noqa: E402
from raven.periods import check_outside_holdout  # noqa: E402
from raven.significance import newey_west_var  # noqa: E402

LAGS = 600
MIN_SWAPS = 2000


def corr_t(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 100:
        return np.nan, np.nan, int(m.sum())
    zx, zy = (x[m] - x[m].mean()) / x[m].std(), (y[m] - y[m].mean()) / y[m].std()
    p = zx * zy
    return float(p.mean()), float(p.mean() / np.sqrt(newey_west_var(p, LAGS))), int(m.sum())


def load_swaps(data, start, end):
    sw = io.load(data, "base_amm", "swap", start, end,
                 columns=["ts_exchange", "pool", "tx_hash", "log_index", "taker_side", "price", "usdc",
                          "removed"], dedupe=False).to_pandas()
    sw = sw[~sw["removed"]].drop_duplicates(["tx_hash", "log_index"], keep="first")   # 2 connections
    return sw.sort_values("ts_local").reset_index(drop=True)


def main(data, out, cache, start="2026-12-07 15:00", end="2026-12-15 00:00"):
    out = Path(out)
    s_us, e_us = io.to_us(start), io.to_us(end)
    check_outside_holdout(s_us, e_us)
    base = fl.build_table(data, s_us, e_us, ["s_qi"], cache_dir=cache)
    t = base["t"].to_numpy()
    bmid = base["s_log_mid"].to_numpy()
    sw = load_swaps(data, s_us - 1800 * S, e_us + 60 * S)
    delay = (sw["ts_local"] - sw["ts_exchange"]) / 1e3
    lines = [f"# Base AMM vs Binance spot: {start} → {end} UTC\n",
             f"Swaps after de-duplication: {len(sw)}. Delay ts_local − block time: median "
             f"{delay.median():.0f} ms, 90th pct {delay.quantile(.9):.0f} ms (block time has 1 s or 200 ms steps).\n"]
    rows, xc = [], []
    for pool, g in sw.groupby("pool"):
        if len(g) < MIN_SWAPS:
            lines.append(f"- pool {pool}: {len(g)} swaps, skipped (fewer than {MIN_SWAPS})")
            continue
        ts = g["ts_local"].to_numpy()
        lp = np.log(g["price"].to_numpy())
        amm = asof(ts, lp, t)
        age = (t - asof(ts, ts.astype(float), t)) / S
        raw = pd.Series((amm - bmid) * 1e4).where(age <= 10)
        gap = (raw - raw.shift().rolling(1800, min_periods=900).mean()).to_numpy()
        signed = np.where(g["taker_side"].to_numpy() == "buy", 1.0, -1.0) * g["usdc"].to_numpy()
        flow = window_sum(ts, signed, t, 30)
        for h in (5, 30):
            fut_b = base[f"y_{h}"].to_numpy()
            past_b = (bmid - np.r_[np.full(h, np.nan), bmid[:-h]]) * 1e4
            fut_a = (np.r_[amm[h:], np.full(h, np.nan)] - amm) * 1e4
            for q, x, y in (("A gap → future Binance", gap, fut_b),
                            ("B past Binance → future AMM", past_b, fut_a),
                            ("D AMM flow 30 s → future Binance", flow, fut_b)):
                c, tt, n = corr_t(x, y)
                rows.append({"pool": pool, "swaps": len(g), "question": q, "horizon_s": h,
                             "corr": c, "t_hac": tt, "n": n})
        rb = (bmid - np.r_[np.full(5, np.nan), bmid[:-5]]) * 1e4
        ra = (amm - np.r_[np.full(5, np.nan), amm[:-5]]) * 1e4
        for k in range(-30, 31, 5):
            shifted = np.r_[ra[k:], np.full(k, np.nan)] if k >= 0 else np.r_[np.full(-k, np.nan), ra[:k]]
            c, tt, n = corr_t(rb, shifted)
            xc.append({"pool": pool, "k_s": k, "corr": c, "t_hac": tt})
    res, xc = pd.DataFrame(rows), pd.DataFrame(xc)
    res.to_csv(out / "lead_lag.csv", index=False)
    xc.to_csv(out / "cross_correlation.csv", index=False)
    lines += ["", "| pool | swaps | question | h (s) | corr | t (HAC) |", "|---|---|---|---|---|---|"]
    lines += [f"| {r.pool} | {r.swaps} | {r.question} | {r.horizon_s} | {r.corr:+.4f} | {r.t_hac:+.1f} |"
              for r in res.itertuples()]
    lines += ["\nCross-correlation of 5 s returns: Binance at t vs AMM at t + k "
              "(k > 0: the AMM moves after Binance).\n", "| pool | k (s) | corr | t |", "|---|---|---|---|"]
    lines += [f"| {r.pool} | {r.k_s:+d} | {r.corr:+.4f} | {r.t_hac:+.1f} |" for r in xc.itertuples()]
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:])
