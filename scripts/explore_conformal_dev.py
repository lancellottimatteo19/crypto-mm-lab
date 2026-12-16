"""Exploratory conformal run on the dev days: python scripts/explore_conformal_dev.py experiments/<folder>

NOT an out-of-sample test: the dev days were already used to build the model. It is
for understanding and for choosing settings, which are then confirmed on new days.

For each test day (a calendar day of dev, the last one cut before the holdout guard):
    train        everything before the calibration block (minus an embargo)
    calibration  the `cal_hours` hours just before the test day
    test         the test day, with every method and setting in the config
It also reports the ridge coefficients: one fit per dev day, and a block bootstrap
95% interval on the fit over all dev days.

Writes results_dev.md and results_dev.csv into the folder. Reads only cached data.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from raven import conformal  # noqa: E402
from raven.feature_lib import build_table  # noqa: E402
from raven.io import to_us  # noqa: E402
from raven.periods import check_outside_holdout  # noqa: E402
from run_experiment import model, usable_rows  # noqa: E402

H_US = 3600 * 1_000_000
DAY_US = 24 * H_US


def intervals(t, scores, cal_t, cal_scores, h, alpha, cfg):
    """name -> q_t array for every method and setting."""
    out = {"static": np.full(len(t), conformal.static_quantile(cal_scores, alpha))}
    both_t, both_s = np.r_[cal_t, t], np.r_[cal_scores, scores]
    for w in cfg["rolling_windows_s"]:
        q = conformal.rolling_quantile(both_t, both_s, h, alpha, w,
                                       cfg.get("rolling_min_points", 300))[len(cal_t):]
        out[f"rolling_{w // 60}min"] = np.where(np.isnan(q), out["static"], q)
    for g in cfg["aci_gammas"]:
        out[f"aci_g{g}"] = conformal.aci_quantiles(t, scores, cal_scores, h, alpha, g)[0]
    return out


def day_rows(day, t, scores, qs):
    hour = (t // H_US)
    rows = []
    for name, q in qs.items():
        cov = scores <= q
        hourly = pd.Series(cov).groupby(hour).mean()
        rows.append({"test_day": day, "method": name, "seconds": len(t), "coverage": cov.mean(),
                     "median_halfwidth_bp": float(np.median(q[np.isfinite(q)])),
                     "infinite_share": float(np.isinf(q).mean()),
                     "hours": len(hourly), "hours_below_85": int((hourly < 0.85).sum()),
                     "worst_hour": hourly.min()})
    return rows


def coefficients(d, inputs, h, alpha_ridge, n_boot, block_s, seed=0):
    """Per-day fits and a moving-block bootstrap on all of d. Coefficients in bp per 1 sd."""
    def fit(rows):
        m = model(alpha_ridge).fit(rows[inputs], rows[f"y_{h}"])
        r = m[-1]
        return np.r_[r.coef_, r.intercept_]
    names = list(inputs) + ["intercept"]
    day = pd.to_datetime(d["t"], unit="us", utc=True).dt.date
    per_day = pd.DataFrame([fit(g) for _, g in d.groupby(day)], columns=names,
                           index=sorted(day.unique()))
    blocks = (d["t"] // (block_s * 1_000_000)).to_numpy()
    ids, first = np.unique(blocks, return_index=True)  # d is sorted by time
    groups = np.split(np.arange(len(d)), first[1:])
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        pick = np.concatenate([groups[i] for i in rng.integers(0, len(ids), len(ids))])
        boot.append(fit(d.iloc[pick]))
    boot = np.array(boot)
    full = fit(d)
    ci = pd.DataFrame({"all_dev": full, "ci_low": np.percentile(boot, 2.5, axis=0),
                       "ci_high": np.percentile(boot, 97.5, axis=0)}, index=names)
    return per_day, ci


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    cfg = yaml.safe_load((args.folder / "config.yaml").read_text(encoding="utf-8"))
    h, inputs, alpha = cfg["horizon"], list(cfg["baseline"]), cfg["alpha"]
    start, end = to_us(cfg["dev"][0]), to_us(cfg["dev"][1])
    check_outside_holdout(start, end)
    table = build_table(Path(cfg["data"]), start, end, inputs, cfg.get("cache"), print)
    d = table.loc[usable_rows(table, inputs, h)].reset_index(drop=True)
    t_all = d["t"].to_numpy()
    embargo = (h + 60) * 1_000_000
    cal_len = int(cfg["cal_hours"] * H_US)
    min_s = cfg.get("min_seconds", 1800)

    rows = []
    first_day = (start // DAY_US + 1) * DAY_US
    for day_start in range(first_day, end, DAY_US):
        day_end = min(day_start + DAY_US, end)
        cal = (t_all >= day_start - cal_len) & (t_all < day_start)
        train = t_all < day_start - cal_len - embargo
        test = (t_all >= day_start) & (t_all < day_end)
        if min(train.sum(), cal.sum(), test.sum()) < min_s:
            continue
        m = model(cfg["ridge_alpha"]).fit(d.loc[train, inputs], d.loc[train, f"y_{h}"])
        err = np.abs(d[f"y_{h}"].to_numpy() - m.predict(d[inputs]))
        qs = intervals(t_all[test], err[test], t_all[cal], err[cal], h, alpha, cfg)
        label = f"{pd.to_datetime(day_start, unit='us'):%Y-%m-%d}"
        print(f"{label}: train {train.sum()} s, calibration {cal.sum()} s, test {test.sum()} s")
        rows += day_rows(label, t_all[test], err[test], qs)
    res = pd.DataFrame(rows)
    res.to_csv(args.folder / "results_dev.csv", index=False)

    per_day, ci = coefficients(d, inputs, h, cfg["ridge_alpha"], cfg["n_boot"], cfg["block_s"])
    summary = res.groupby("method", sort=False).agg(
        coverage=("coverage", "mean"), worst_day=("coverage", "min"),
        median_halfwidth_bp=("median_halfwidth_bp", "mean"),
        infinite_share=("infinite_share", "max"),
        hours_below_85=("hours_below_85", "sum"), hours=("hours", "sum"),
        worst_hour=("worst_hour", "min"))
    lines = [f"# {args.folder.name}: exploratory, dev days only (NOT out-of-sample)\n",
             f"Dev {cfg['dev'][0]} → {cfg['dev'][1]} UTC, horizon {h} s, target {1 - alpha:.0%}. "
             f"Each test day: ridge trained on earlier days, calibrated on the {cfg['cal_hours']} h before it.\n",
             "## Coverage, averaged over test days\n",
             "| method | coverage | worst day | median finite half-width (bp) | infinite, worst day | hours below 85% | worst hour |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {k} | {r.coverage:.3f} | {r.worst_day:.3f} | {r.median_halfwidth_bp:.2f} | {r.infinite_share:.1%} | "
              f"{int(r.hours_below_85)}/{int(r.hours)} | {r.worst_hour:.3f} |" for k, r in summary.iterrows()]
    lines += ["\n## By test day\n", "| day | method | coverage | finite half-width (bp) | infinite | hours below 85% |",
              "|---|---|---|---|---|---|"]
    lines += [f"| {r.test_day} | {r.method} | {r.coverage:.3f} | {r.median_halfwidth_bp:.2f} | {r.infinite_share:.1%} | "
              f"{r.hours_below_85}/{r.hours} |" for r in res.itertuples()]
    lines += ["\n## Ridge coefficients (bp of 5 s return per 1 sd of the input)\n",
              f"All dev with a moving-block bootstrap ({cfg['n_boot']} draws, {cfg['block_s']} s blocks), "
              "then one fit per day.\n",
              "| input | all dev | 95% interval |", "|---|---|---|"]
    lines += [f"| {k} | {r.all_dev:.4f} | [{r.ci_low:.4f}, {r.ci_high:.4f}] |" for k, r in ci.iterrows()]
    lines += ["", "| day | " + " | ".join(per_day.columns) + " |", "|---" * (len(per_day.columns) + 1) + "|"]
    lines += [f"| {k} | " + " | ".join(f"{v:.4f}" for v in r) + " |" for k, r in per_day.iterrows()]
    text = "\n".join(lines) + "\n"
    (args.folder / "results_dev.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
