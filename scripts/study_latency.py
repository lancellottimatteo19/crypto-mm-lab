"""How much of the forecast survives the time to compute and to reach the exchange?

python scripts/study_latency.py <data> <out_folder> <cache_folder> [start end]

1. Out-of-fold forecasts of the current model (ridge on queue imbalance + basis, purged
   5-fold CV on dev) are scored against the move the order would actually face: the spot
   mid from t + L to t + L + h, for L = 0 ... 1000 ms.
2. Real L: the one-way delay to Binance, estimated from the data as the median of
   ts_local - ts_exchange of spot trades (the order travels the same route the other way).
   The two clocks are not synchronised, so this is an estimate.
3. Compute time of one live decision: update the inputs and predict, timed in Python.
Writes <out_folder>/results.md and latency_curve.csv. Dev data only, nothing new is fitted
beyond the existing model, so this adds no variant to REGISTRO's count.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from raven import feature_lib as fl  # noqa: E402
from raven import io  # noqa: E402
from raven.features import HORIZONS  # noqa: E402
from raven.model import purged_folds  # noqa: E402
from raven.periods import check_outside_holdout  # noqa: E402
from raven.significance import newey_west_var  # noqa: E402

INPUTS = ["s_qi", "p_qi", "basis_dev_5m", "basis_z_5m", "basis_dev_30m", "basis_z_30m"]


def one_way_delay_ms(data, start, end):
    tr = io.load(data, "binance_spot", "aggTrade", start, end, columns=["ts_exchange"]).to_pandas()
    d = (tr["ts_local"] - tr["ts_exchange"] * (1 if tr["ts_exchange"].max() > 1e14 else 1000)) / 1e3
    return float(d.median()), float(d.quantile(0.9))


def compute_time_us(table):
    """Median time of one decision step in pure Python/numpy, and with sklearn's predict."""
    X = table[INPUTS].dropna().to_numpy()[:5000]
    w, b = np.random.default_rng(0).normal(size=len(INPUTS)), 0.1
    model = make_pipeline(StandardScaler(), Ridge(alpha=1000)).fit(X, X[:, 0])
    mean, var, n = 0.0, 0.0, 0
    t_np, t_sk = [], []
    for row in X[:2000]:
        t0 = time.perf_counter()
        bq, aq = 1.3, 0.7                                    # new best quote arrives
        qi = (bq - aq) / (bq + aq)
        basis = row[2]
        n += 1                                               # running mean/var of the basis
        delta = basis - mean
        mean += delta / n
        var += delta * (basis - mean)
        x = row.copy()
        x[0], x[2], x[3] = qi, basis - mean, (basis - mean) / np.sqrt(var / n + 1e-12)
        float(x @ w + b)
        t_np.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        model.predict(row[None, :])
        t_sk.append(time.perf_counter() - t0)
    return np.median(t_np) * 1e6, np.median(t_sk) * 1e6


def main(data, out, cache, start="2026-11-30 14:00", end="2026-12-04 10:00"):
    out = Path(out)
    s_us, e_us = io.to_us(start), io.to_us(end)
    check_outside_holdout(s_us, e_us)
    lat_cols = [fl._lat_name(h, ms) for h in HORIZONS for ms in fl.LATENCY_MS]
    table = fl.build_table(data, s_us, e_us, INPUTS + lat_cols, cache_dir=cache)
    rows = []
    for h in HORIZONS:
        ok = ((table["s_age"] <= 2) & (table["p_age"] <= 2) & (table[f"label_age_{h}"] <= 2)
              & table[INPUTS + [f"y_{h}"]].notna().all(axis=1)).to_numpy()
        d = table.loc[ok].reset_index(drop=True)
        X, y = d[INPUTS].to_numpy(), d[f"y_{h}"].to_numpy()
        oof = np.full(len(d), np.nan)
        for tr, te in purged_folds(d["t"].to_numpy() / 1e6, 5, h, 1800, 60):
            oof[te] = make_pipeline(StandardScaler(), Ridge(alpha=1000)).fit(X[tr], y[tr]).predict(X[te])
        for ms in fl.LATENCY_MS:
            yl = d[fl._lat_name(h, ms)].to_numpy()
            m = np.isfinite(yl) & np.isfinite(oof)
            ic = np.corrcoef(oof[m], yl[m])[0, 1]
            zx, zy = (oof[m] - oof[m].mean()) / oof[m].std(), (yl[m] - yl[m].mean()) / yl[m].std()
            t_ic = (zx * zy).mean() / np.sqrt(newey_west_var(zx * zy, 600))
            rows.append({"horizon_s": h, "latency_ms": ms, "n": int(m.sum()),
                         "r2_zero": 1 - np.sum((yl[m] - oof[m]) ** 2) / np.sum(yl[m] ** 2),
                         "pearson_ic": ic, "ic_t": t_ic})
    curve = pd.DataFrame(rows)
    curve["share_of_r2_at_0"] = curve["r2_zero"] / curve.groupby("horizon_s")["r2_zero"].transform("first")
    curve.to_csv(out / "latency_curve.csv", index=False)
    med, p90 = one_way_delay_ms(data, s_us, e_us)
    t_np, t_sk = compute_time_us(table)

    lines = [f"# Latency study: dev {start} → {end} UTC\n",
             "Model: ridge (alpha 1000) on queue imbalances + basis, out-of-fold (5 purged folds).",
             "Target: spot mid move from t + L to t + L + h (the order reaches Binance L ms after the decision).\n",
             f"One-way delay Binance → VPS (median of ts_local − ts_exchange on spot trades): **{med:.0f} ms**, "
             f"90th percentile {p90:.0f} ms (clocks not synchronised: an estimate).",
             f"Compute time of one decision: **{t_np:.1f} µs** in numpy, {t_sk:.0f} µs through sklearn's predict.\n",
             "| horizon | L (ms) | R² vs 0 | share of R² at L = 0 | Pearson IC | IC t (HAC) |", "|---|---|---|---|---|---|"]
    lines += [f"| {r.horizon_s} | {r.latency_ms} | {r.r2_zero:.4f} | {r.share_of_r2_at_0:.0%} | "
              f"{r.pearson_ic:.4f} | {r.ic_t:+.1f} |" for r in curve.itertuples()]
    for h in HORIZONS:
        c = curve[curve["horizon_s"] == h]
        lines.append(f"\nAt the real delay (~{med:.0f} ms, interpolated) the {h} s forecast keeps "
                     f"R² ≈ {np.interp(med, c['latency_ms'], c['r2_zero']):.4f} "
                     f"({np.interp(med, c['latency_ms'], c['share_of_r2_at_0']):.0%} of the value at L = 0).")
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:])
