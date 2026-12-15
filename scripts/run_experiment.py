"""Run one experiment folder: python scripts/run_experiment.py experiments/<folder>

The folder holds a config.yaml (what to test). This script builds the feature table
(cached per hour), fits a ridge for the baseline and for every variant, and writes the
results back into the same folder:
    results_cv.md / results_cv_folds.csv     purged cross-validation on the dev period
    results_fresh.md / results_fresh.csv     one fit on dev, scored on the fresh period
                                             (only with --fresh, only once)
    run_info.json                            when, which code version, how many rows

Every variant is fitted on the SAME seconds (those where all variants have all their
inputs), so differences come from the features, not from different samples.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from raven.evaluation import return_metrics  # noqa: E402
from raven.feature_lib import build_table  # noqa: E402
from raven.io import to_us  # noqa: E402
from raven.model import purged_folds  # noqa: E402
from raven.periods import FRESH_START, check_outside_holdout  # noqa: E402

THRESHOLDS = {5: (0.5, 1, 2), 30: (1, 2, 4)}
MAX_QUOTE_AGE_S = 2


def load_config(folder: Path) -> dict:
    cfg = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
    for key in ("data", "dev", "horizons", "baseline", "variants"):
        if key not in cfg:
            raise KeyError(f"config.yaml needs '{key}'")
    return cfg


def variant_columns(cfg) -> dict[str, list[str]]:
    """name -> full input list (baseline + the variant's extra columns). 'all' joins all."""
    base = list(cfg["baseline"])
    out = {"baseline": base}
    extras = {k: list(v) for k, v in cfg["variants"].items() if v != "all"}
    for name, cols in cfg["variants"].items():
        add = [c for v in extras.values() for c in v] if cols == "all" else list(cols)
        out[name] = base + [c for c in dict.fromkeys(add) if c not in base]
    return out


def usable_rows(table: pd.DataFrame, inputs: list[str], horizon: int) -> np.ndarray:
    fresh = (table["s_age"] <= MAX_QUOTE_AGE_S) & (table["p_age"] <= MAX_QUOTE_AGE_S)
    label = table[f"y_{horizon}"].notna() & (table[f"label_age_{horizon}"] <= MAX_QUOTE_AGE_S)
    finite = np.isfinite(table[inputs].to_numpy()).all(axis=1)
    return (fresh & label).to_numpy() & finite


def model(alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def score(y, p, horizon) -> dict:
    m = return_metrics(y, p, THRESHOLDS[horizon])
    m["spearman_ic"] = spearmanr(p, y).statistic if len(y) > 2 else np.nan
    return m


def cross_validation(table, variants, cfg, log):
    cv = cfg.get("cv", {})
    k, embargo = cv.get("folds", 5), cv.get("embargo_s", 60)
    lookback = cv.get("lookback_s", 1800)
    alpha = cfg.get("alpha", 1000.0)
    all_inputs = sorted({c for v in variants.values() for c in v})
    rows = []
    for h in cfg["horizons"]:
        ok = usable_rows(table, all_inputs, h)
        d = table.loc[ok].reset_index(drop=True)
        log(f"horizon {h}s: {ok.sum()} usable seconds of {len(table)} ({ok.mean():.1%})")
        t_s, y = d["t"].to_numpy() / 1e6, d[f"y_{h}"].to_numpy()
        folds = list(purged_folds(t_s, k, h, lookback, embargo))
        for name, inputs in variants.items():
            X = d[inputs].to_numpy()
            for i, (tr, te) in enumerate(folds):
                p = model(alpha).fit(X[tr], y[tr]).predict(X[te])
                rows.append({"horizon_s": h, "variant": name, "fold": i, "n_train": len(tr),
                             "n_test": len(te), "coverage": ok.mean(),
                             "test_start": pd.to_datetime(t_s[te[0]], unit="s", utc=True),
                             **score(y[te], p, h)})
    return pd.DataFrame(rows)


def cv_report(folds: pd.DataFrame) -> str:
    lines = []
    for h, g in folds.groupby("horizon_s"):
        base = g[g["variant"] == "baseline"].set_index("fold")
        lines += [f"\n### Horizon {h} s  ({int(g['n_test'][g['variant'] == 'baseline'].sum())} test seconds,"
                  f" coverage {g['coverage'].iloc[0]:.1%})\n",
                  "| variant | R² vs 0 (mean ± sd) | Δ R² vs baseline | folds better | Pearson IC | Spearman IC |",
                  "|---|---|---|---|---|---|"]
        for name, v in g.groupby("variant", sort=False):
            v = v.set_index("fold")
            d = v["r2_zero"] - base["r2_zero"]
            lines.append(f"| {name} | {v['r2_zero'].mean():.4f} ± {v['r2_zero'].std():.4f} | "
                         f"{d.mean():+.4f} | {int((d > 0).sum())}/{len(d)} | "
                         f"{v['pearson_ic'].mean():.4f} | {v['spearman_ic'].mean():.4f} |")
    return "\n".join(lines) + "\n"


def fresh_test(cfg, variants, dev_table, data, cache, log):
    start = max(to_us(cfg["fresh"][0]), FRESH_START)
    end = to_us(cfg["fresh"][1])
    check_outside_holdout(start, end)
    cols = sorted({c for v in variants.values() for c in v})
    table = build_table(data, start, end, cols, cache, log)
    rows = []
    alpha = cfg.get("alpha", 1000.0)
    all_inputs = sorted({c for v in variants.values() for c in v})
    for h in cfg["horizons"]:
        tr_ok = usable_rows(dev_table, all_inputs, h)
        te_ok = usable_rows(table, all_inputs, h)
        for name, inputs in variants.items():
            m = model(alpha).fit(dev_table.loc[tr_ok, inputs], dev_table.loc[tr_ok, f"y_{h}"])
            p = m.predict(table.loc[te_ok, inputs])
            rows.append({"horizon_s": h, "variant": name, "n_test": int(te_ok.sum()),
                         "coverage": te_ok.mean(), **score(table.loc[te_ok, f"y_{h}"].to_numpy(), p, h)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--fresh", action="store_true",
                    help="also score once on the fresh period (refused if already done)")
    args = ap.parse_args()
    folder = args.folder
    cfg = load_config(folder)
    log_file = (folder / "log.txt").open("a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")

    data = Path(cfg["data"])
    cache = ROOT / cfg.get("cache", "cache")
    start, end = to_us(cfg["dev"][0]), to_us(cfg["dev"][1])
    check_outside_holdout(start, end)
    if args.fresh and (folder / "results_fresh.md").exists():
        sys.exit("results_fresh.md already exists: the fresh period is scored once per experiment.")

    t0 = time.time()
    variants = variant_columns(cfg)
    cols = sorted({c for v in variants.values() for c in v})
    log(f"=== {folder.name}  {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC")
    dev = build_table(data, start, end, cols, cache, log)
    folds = cross_validation(dev, variants, cfg, log)
    folds.to_csv(folder / "results_cv_folds.csv", index=False)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip() or "unknown"
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "scripts"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip())
    header = (f"# {folder.name}: cross-validation on dev\n\n"
              f"Dev {cfg['dev'][0]} → {cfg['dev'][1]} UTC, ridge alpha {cfg.get('alpha', 1000)}, "
              f"{cfg.get('cv', {}).get('folds', 5)} purged folds. Code {commit}{' (modified)' if dirty else ''}.\n"
              f"Variants tried: {len(variants) - 1} × {len(cfg['horizons'])} horizons.\n")
    (folder / "results_cv.md").write_text(header + cv_report(folds), encoding="utf-8")
    log(cv_report(folds))

    info = {"run_utc": str(pd.Timestamp.now(tz="UTC")), "code": commit, "code_modified": dirty,
            "dev_seconds": len(dev), "minutes": round((time.time() - t0) / 60, 1),
            "variants": variants}
    if args.fresh:
        res = fresh_test(cfg, variants, dev, data, cache, log)
        res.to_csv(folder / "results_fresh.csv", index=False)
        lines = [f"# {folder.name}: fresh period (scored once)\n",
                 f"Trained on all of dev, tested on {cfg['fresh'][0]} → {cfg['fresh'][1]} UTC. Code {commit}.\n",
                 "| horizon | variant | R² vs 0 | Pearson IC | Spearman IC | test seconds |",
                 "|---|---|---|---|---|---|"]
        lines += [f"| {r.horizon_s} | {r.variant} | {r.r2_zero:.4f} | {r.pearson_ic:.4f} | "
                  f"{r.spearman_ic:.4f} | {r.n_test} |" for r in res.itertuples()]
        (folder / "results_fresh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        log("\n".join(lines))
        info["fresh_run_utc"] = str(pd.Timestamp.now(tz="UTC"))
    (folder / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
