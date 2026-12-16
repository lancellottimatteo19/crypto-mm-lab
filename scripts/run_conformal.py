"""Conformal intervals around the ridge baseline: python scripts/run_conformal.py experiments/<folder>

Question: does a 90% prediction interval around the 5 s spot forecast still hold 90%
on data the model never saw, and which recalibration keeps it there?

Steps (all periods from the folder's config.yaml, all checked against the holdout guard):
    1. fit the baseline ridge on the train period
    2. absolute errors on the calibration period (the days just before the holdout)
    3. on the fresh period, intervals from three methods (see raven.conformal):
       static split conformal, rolling one-hour window, adaptive conformal inference
    4. write into the folder: results_fresh.md, coverage_by_hour.csv,
       coverage_over_time.png, run_info.json

The fresh period is scored once: the script refuses to run if results_fresh.md exists.
--sample runs on the repository sample instead, writes into a temporary folder and
does not count as a use of the fresh period.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from raven import conformal  # noqa: E402
from raven.evaluation import return_metrics  # noqa: E402
from raven.feature_lib import build_table  # noqa: E402
from raven.io import to_us  # noqa: E402
from raven.periods import FRESH_START, check_outside_holdout  # noqa: E402
from run_experiment import model, usable_rows  # noqa: E402

METHODS = ("static", "rolling_1h", "aci")


def periods(cfg, sample: bool):
    out = {k: (to_us(cfg[k][0]), to_us(cfg[k][1])) for k in ("train", "calibration", "fresh")}
    if not sample:
        out["fresh"] = (max(out["fresh"][0], FRESH_START), out["fresh"][1])
    for start, end in out.values():
        check_outside_holdout(start, end)
    return out


def sample_config(cfg):
    """Same settings on the 4 minutes of sample data (smoke test only)."""
    return {**cfg, "data": str(ROOT / "sample_data"), "cache": None,
            "train": ["2026-12-01 14:46:00", "2026-12-01 14:48:00"],
            "calibration": ["2026-12-01 14:48:00", "2026-12-01 14:49:00"],
            "fresh": ["2026-12-01 14:49:00", "2026-12-01 14:50:00"],
            "rolling_window_s": 30, "rolling_min_points": 10}


def hourly(res: pd.DataFrame) -> pd.DataFrame:
    res = res.assign(hour=pd.to_datetime(res["t"], unit="us", utc=True).dt.floor("h"))
    g = res.groupby("hour")
    out = pd.DataFrame({"seconds": g.size(), "y_std_bp": g["y"].std(),
                        "abs_err_median_bp": g["score"].median()})
    for m in METHODS:
        out[f"cover_{m}"] = g[f"cover_{m}"].mean()
        out[f"halfwidth_{m}_bp"] = g[f"q_{m}"].median()
    return out.reset_index()


def report(name, cfg, p, res, hours, cal_scores, point, commit) -> str:
    fmt = "%Y-%m-%d %H:%M"
    when = {k: f"{pd.to_datetime(a, unit='us'):{fmt}} → {pd.to_datetime(b, unit='us'):{fmt}}"
            for k, (a, b) in p.items()}
    target = 1 - cfg["alpha"]
    lines = [f"# {name}: conformal intervals on the fresh period (scored once)\n",
             f"Ridge on {cfg['baseline']} (alpha {cfg['ridge_alpha']}), horizon {cfg['horizon']} s, "
             f"target coverage {target:.0%}. Code {commit}.\n",
             f"- Train {when['train']} UTC, calibration {when['calibration']} UTC "
             f"({len(cal_scores)} seconds), fresh {when['fresh']} UTC ({len(res)} usable seconds).",
             f"- Point forecast on fresh: R² vs 0 {point['r2_zero']:.4f}, Pearson IC {point['pearson_ic']:.4f}.",
             f"- Rolling window {cfg['rolling_window_s']} s; ACI gamma {cfg['aci_gamma']}.\n",
             "| method | coverage | median half-width (bp) | hours below 85% | worst hour | "
             "worst day | ρ(hourly coverage, hourly σ_y) |",
             "|---|---|---|---|---|---|---|"]
    days = res.assign(day=pd.to_datetime(res["t"], unit="us", utc=True).dt.date).groupby("day")
    for m in METHODS:
        c = hours[f"cover_{m}"]
        rho = spearmanr(c, hours["y_std_bp"], nan_policy="omit").statistic
        q = res[f"q_{m}"]
        lines.append(f"| {m} | {res[f'cover_{m}'].mean():.3f} | {q[np.isfinite(q)].median():.2f} | "
                     f"{int((c < 0.85).sum())}/{len(c)} | {c.min():.3f} | "
                     f"{days[f'cover_{m}'].mean().min():.3f} | {rho:+.2f} |")
    if "aci" in METHODS:
        lines.append(f"\nACI gave an infinite interval in {np.isinf(res['q_aci']).mean():.2%} of seconds.")
    lines += ["\n## Coverage by day\n", "| day | seconds | σ_y (bp) | " +
              " | ".join(METHODS) + " |", "|---|---|---|" + "---|" * len(METHODS)]
    for day, d in days:
        lines.append(f"| {day} | {len(d)} | {d['y'].std():.2f} | " +
                     " | ".join(f"{d[f'cover_{m}'].mean():.3f}" for m in METHODS) + " |")
    return "\n".join(lines) + "\n"


def plot(hours: pd.DataFrame, target: float, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"static": "#c0392b", "rolling_1h": "#2471a3", "aci": "#1e8449"}
    labels = {"static": "static split conformal", "rolling_1h": "rolling 1 h window", "aci": "ACI"}
    fig, (a, b) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True,
                               gridspec_kw={"height_ratios": [3, 2]})
    for m in METHODS:
        a.plot(hours["hour"], hours[f"cover_{m}"], color=colors[m], lw=1.2, label=labels[m])
        b.plot(hours["hour"], hours[f"halfwidth_{m}_bp"], color=colors[m], lw=1.0)
    a.axhline(target, color="black", ls="--", lw=0.8)
    a.set_ylabel("hourly coverage")
    a.set_ylim(max(0.5, hours[[f"cover_{m}" for m in METHODS]].min().min() - 0.02), 1.0)
    a.legend(loc="lower left", frameon=False, ncol=3)
    a.set_title(f"90% intervals for the 5 s spot forecast on unseen data (dashed: target {target:.0%})",
                loc="left", fontsize=11)
    b.plot(hours["hour"], hours["y_std_bp"], color="grey", lw=0.8, ls=":", label="σ of realised 5 s return")
    b.set_ylabel("bp (log scale)")
    b.set_yscale("log")
    b.legend(loc="upper left", frameon=False)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--sample", action="store_true", help="smoke test on sample_data")
    args = ap.parse_args()
    cfg = yaml.safe_load((args.folder / "config.yaml").read_text(encoding="utf-8"))
    out = args.folder
    if args.sample:
        cfg = sample_config(cfg)
        out = Path(tempfile.mkdtemp(prefix="conformal_sample_"))
    elif (out / "results_fresh.md").exists():
        sys.exit("results_fresh.md already exists: the fresh period is scored once per experiment.")
    log_file = (out / "log.txt").open("a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")

    t0 = time.time()
    h, inputs, alpha = cfg["horizon"], list(cfg["baseline"]), cfg["alpha"]
    p = periods(cfg, args.sample)
    data, cache = Path(cfg["data"]), cfg.get("cache")
    log(f"=== {args.folder.name}  {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC")

    dev = build_table(data, p["train"][0], p["calibration"][1], inputs, cache, log)
    ok = usable_rows(dev, inputs, h)
    embargo = (h + 60) * 1_000_000
    train = ok & (dev["t"] < p["train"][1] - embargo).to_numpy()
    cal = ok & (dev["t"] >= p["calibration"][0]).to_numpy()
    m = model(cfg["ridge_alpha"]).fit(dev.loc[train, inputs], dev.loc[train, f"y_{h}"])
    cal_t = dev.loc[cal, "t"].to_numpy()
    cal_scores = np.abs(dev.loc[cal, f"y_{h}"].to_numpy() - m.predict(dev.loc[cal, inputs]))
    log(f"train {train.sum()} s, calibration {cal.sum()} s")

    fresh = build_table(data, p["fresh"][0], p["fresh"][1], inputs, cache, log)
    ok = usable_rows(fresh, inputs, h)
    res = pd.DataFrame({"t": fresh.loc[ok, "t"].to_numpy(), "y": fresh.loc[ok, f"y_{h}"].to_numpy()})
    res["pred"] = m.predict(fresh.loc[ok, inputs])
    res["score"] = np.abs(res["y"] - res["pred"])
    log(f"fresh {len(res)} usable seconds of {len(fresh)}")

    q_static = conformal.static_quantile(cal_scores, alpha)
    res["q_static"] = q_static
    both_t = np.r_[cal_t, res["t"].to_numpy()]
    both_s = np.r_[cal_scores, res["score"].to_numpy()]
    q_roll = conformal.rolling_quantile(both_t, both_s, h, alpha, cfg["rolling_window_s"],
                                        cfg.get("rolling_min_points", 300))[len(cal_t):]
    res["q_rolling_1h"] = np.where(np.isnan(q_roll), q_static, q_roll)
    res["q_aci"], res["alpha_aci"] = conformal.aci_quantiles(
        res["t"].to_numpy(), res["score"].to_numpy(), cal_scores, h, alpha, cfg["aci_gamma"])
    for name in METHODS:
        res[f"cover_{name}"] = res["score"] <= res[f"q_{name}"]

    hours = hourly(res)
    hours.to_csv(out / "coverage_by_hour.csv", index=False)
    plot(hours, 1 - alpha, out / "coverage_over_time.png")
    point = return_metrics(res["y"].to_numpy(), res["pred"].to_numpy(), (1,))
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip() or "unknown"
    except OSError:  # git not installed on this machine
        commit = "unknown (no git)"
    text = report(args.folder.name, cfg, p, res, hours, cal_scores, point, commit)
    (out / "results_fresh.md").write_text(text, encoding="utf-8")
    log(text)
    info = {"run_utc": str(pd.Timestamp.now(tz="UTC")), "code": commit, "sample": args.sample,
            "train_seconds": int(train.sum()), "calibration_seconds": int(cal.sum()),
            "fresh_seconds": len(res), "minutes": round((time.time() - t0) / 60, 1)}
    (out / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log(f"done in {info['minutes']} min, results in {out}")


if __name__ == "__main__":
    main()
