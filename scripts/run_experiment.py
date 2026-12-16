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
from raven.online import rls_predict  # noqa: E402
from raven.significance import benjamini_hochberg, diebold_mariano  # noqa: E402
from raven.periods import FRESH_START, check_fresh_unused, check_outside_holdout  # noqa: E402

THRESHOLDS = {5: (0.5, 1, 2), 30: (1, 2, 4)}
MAX_QUOTE_AGE_S = 2


def load_config(folder: Path) -> dict:
    cfg = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
    for key in ("data", "dev", "horizons", "baseline", "variants"):
        if key not in cfg:
            raise KeyError(f"config.yaml needs '{key}'")
    return cfg


def variant_columns(cfg) -> dict[str, list[str]]:
    """name -> full input list. A variant is a list of columns added to the baseline,
    {add: [...], drop: [...]} to also remove baseline columns, or "all" (every added
    column of the other variants together)."""
    base = list(cfg["baseline"])
    out = {"baseline": base}

    def spec(v):
        return (list(v), []) if isinstance(v, list) else (list(v.get("add", [])), list(v.get("drop", [])))
    specs = {k: spec(v) for k, v in cfg["variants"].items() if v != "all"}
    for name, v in cfg["variants"].items():
        if v == "all":
            add, drop = [c for a, _ in specs.values() for c in a], []
        else:
            add, drop = specs[name]
        cols = [c for c in base if c not in drop]
        out[name] = cols + [c for c in dict.fromkeys(add) if c not in cols]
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
    """Purged K-fold ridge for every variant on the same seconds.

    Returns (per-fold metrics, significance table): the second compares each variant's
    out-of-fold predictions with the baseline's (Diebold-Mariano, HAC, then BH over all).
    """
    cv = cfg.get("cv", {})
    k, embargo = cv.get("folds", 5), cv.get("embargo_s", 60)
    lookback = cv.get("lookback_s", 1800)
    dm_lags = cv.get("dm_lags_s", 600)
    alpha = cfg.get("alpha", 1000.0)
    all_inputs = sorted({c for v in variants.values() for c in v})
    rows, sig = [], []
    for h in cfg["horizons"]:
        ok = usable_rows(table, all_inputs, h)
        d = table.loc[ok].reset_index(drop=True)
        log(f"horizon {h}s: {ok.sum()} usable seconds of {len(table)} ({ok.mean():.1%})")
        t_s, y = d["t"].to_numpy() / 1e6, d[f"y_{h}"].to_numpy()
        folds = list(purged_folds(t_s, k, h, lookback, embargo))
        oof = {}
        for name, inputs in variants.items():
            X = d[inputs].to_numpy()
            oof[name] = np.full(len(d), np.nan)
            for i, (tr, te) in enumerate(folds):
                p = model(alpha).fit(X[tr], y[tr]).predict(X[te])
                oof[name][te] = p
                rows.append({"horizon_s": h, "variant": name, "fold": i, "n_train": len(tr),
                             "n_test": len(te), "coverage": ok.mean(),
                             "test_start": pd.to_datetime(t_s[te[0]], unit="s", utc=True),
                             **score(y[te], p, h)})
        for name in variants:
            if name != "baseline":
                sig.append({"horizon_s": h, "variant": name,
                            **diebold_mariano(y, oof["baseline"], oof[name], dm_lags)})
    sig = pd.DataFrame(sig, columns=["horizon_s", "variant", "dm_t", "dm_p"])
    sig["bh_q"] = benjamini_hochberg(sig["dm_p"].to_numpy()) if len(sig) else []
    return pd.DataFrame(rows), sig


def walk_forward(table, cfg, log) -> pd.DataFrame:
    """Batch ridge refitted on a rolling window vs online ridge (RLS), same seconds.

    Ridge: every refit_s, fit on the last lookback_s seconds whose labels were known
    lead_s before the activation; used for the next refit_s. RLS: learns every second.
    Both are scored only from the first ridge activation on, where both exist.
    """
    wf = cfg["walk_forward"]
    inputs = list(cfg["baseline"])
    lookback, refit, lead = wf.get("lookback_s", 16 * 3600), wf.get("refit_s", 2 * 3600), wf.get("lead_s", 60)
    alpha = cfg.get("alpha", 1000.0)
    rows, preds = [], {}
    t = table["t"].to_numpy()
    if len(t) > 1 and not np.all(np.diff(t) == 1_000_000):
        raise ValueError("walk_forward needs one row per second")
    for h in cfg["horizons"]:
        ok = usable_rows(table, inputs, h)
        X, y = table[inputs].to_numpy(), table[f"y_{h}"].to_numpy()
        ridge = np.full(len(t), np.nan)
        first = t[0] + lookback * 1_000_000 + lead * 1_000_000
        for act in range(int(first), int(t[-1]) + 1, refit * 1_000_000):
            cut = act - lead * 1_000_000
            tr = ok & (t >= cut - lookback * 1_000_000) & (t + h * 1_000_000 < cut)
            te = ok & (t >= act) & (t < act + refit * 1_000_000)
            if tr.sum() >= wf.get("min_train", 1000) and te.any():
                ridge[te] = model(alpha).fit(X[tr], y[tr]).predict(X[te])
        variants = {"ridge_rolling": ridge}
        for hl in wf.get("rls_half_life_s", [4 * 3600]):
            log(f"  RLS h={h}s half-life {hl} s ...")
            variants[f"rls_hl{hl / 3600:g}h"] = rls_predict(X, y, ok, h, hl, alpha, warmup=wf.get("rls_warmup_s", 3600))
        common = ok & np.all([np.isfinite(v) for v in variants.values()], axis=0)
        for name, p in variants.items():
            r = {"horizon_s": h, "model": name, "n_test": int(common.sum()),
                 **score(y[common], p[common], h)}
            if name != "ridge_rolling":
                r.update(diebold_mariano(y[common], ridge[common], p[common], cfg.get("cv", {}).get("dm_lags_s", 600)))
            rows.append(r)
    out = pd.DataFrame(rows)
    if "dm_p" in out:
        out["bh_q"] = np.nan
        m = out["dm_p"].notna()
        out.loc[m, "bh_q"] = benjamini_hochberg(out.loc[m, "dm_p"].to_numpy())
    return out


def wf_report(res: pd.DataFrame, cfg) -> str:
    wf = cfg["walk_forward"]
    lines = [f"\n## Walk-forward: rolling ridge vs online ridge (inputs = baseline)\n",
             f"Ridge refitted every {wf.get('refit_s', 7200) / 3600:g} h on the last "
             f"{wf.get('lookback_s', 57600) / 3600:g} h; RLS learns each second. Same test seconds.\n",
             "| horizon | model | R² vs 0 | Pearson IC | DM t vs ridge | BH q | test seconds |",
             "|---|---|---|---|---|---|---|"]
    for r in res.itertuples():
        dm = f"{r.dm_t:+.2f}" if hasattr(r, "dm_t") and np.isfinite(getattr(r, "dm_t", np.nan)) else "–"
        q = f"{r.bh_q:.3f}" if hasattr(r, "bh_q") and np.isfinite(getattr(r, "bh_q", np.nan)) else "–"
        lines.append(f"| {r.horizon_s} | {r.model} | {r.r2_zero:.4f} | {r.pearson_ic:.4f} | {dm} | {q} | {r.n_test} |")
    return "\n".join(lines) + "\n"


def cv_report(folds: pd.DataFrame, sig: pd.DataFrame) -> str:
    lines = []
    for h, g in folds.groupby("horizon_s"):
        base = g[g["variant"] == "baseline"].set_index("fold")
        sg = sig[sig["horizon_s"] == h].set_index("variant")
        lines += [f"\n### Horizon {h} s  ({int(g['n_test'][g['variant'] == 'baseline'].sum())} test seconds,"
                  f" coverage {g['coverage'].iloc[0]:.1%})\n",
                  "| variant | R² vs 0 (mean ± sd) | Δ R² vs baseline | folds better | DM t | BH q |"
                  " Pearson IC | Spearman IC |",
                  "|---|---|---|---|---|---|---|---|"]
        for name, v in g.groupby("variant", sort=False):
            v = v.set_index("fold")
            d = v["r2_zero"] - base["r2_zero"]
            dm = f"{sg.loc[name, 'dm_t']:+.2f} | {sg.loc[name, 'bh_q']:.3f}" if name in sg.index else "– | –"
            lines.append(f"| {name} | {v['r2_zero'].mean():.4f} ± {v['r2_zero'].std():.4f} | "
                         f"{d.mean():+.4f} | {int((d > 0).sum())}/{len(d)} | {dm} | "
                         f"{v['pearson_ic'].mean():.4f} | {v['spearman_ic'].mean():.4f} |")
    lines.append("\nDM t: Diebold-Mariano on out-of-fold squared errors, variant vs baseline, "
                 "Newey-West errors; > 0 means the variant is better. BH q: Benjamini-Hochberg "
                 "over every variant and horizon in this table (q < 0.05: unlikely to be luck).")
    return "\n".join(lines) + "\n"


def fresh_test(cfg, variants, dev_table, data, cache, log):
    """Fit on all of dev, score once on the fresh period.

    Ridge variants are fitted once on dev. With `fresh_rls: {variant, half_life_s}` an
    online ridge on that variant's inputs also runs: it learns through dev, then carries
    on through the fresh period (the holdout days in between are skipped, never read).
    Every model is scored on the same fresh seconds; DM tests are against the baseline.
    Returns (per-model metrics, per-day R²).
    """
    start = max(to_us(cfg["fresh"][0]), FRESH_START)
    end = to_us(cfg["fresh"][1])
    check_outside_holdout(start, end)
    check_fresh_unused(start)
    cols = sorted({c for v in variants.values() for c in v})
    table = build_table(data, start, end, cols, cache, log)
    alpha = cfg.get("alpha", 1000.0)
    lags = cfg.get("cv", {}).get("dm_lags_s", 600)
    rls_cfg = cfg.get("fresh_rls")
    rows, days = [], []
    for h in cfg["horizons"]:
        tr_ok = usable_rows(dev_table, cols, h)
        te_ok = usable_rows(table, cols, h)
        y = table.loc[te_ok, f"y_{h}"].to_numpy()
        preds = {}
        for name, inputs in variants.items():
            m = model(alpha).fit(dev_table.loc[tr_ok, inputs], dev_table.loc[tr_ok, f"y_{h}"])
            preds[name] = m.predict(table.loc[te_ok, inputs])
        if rls_cfg:
            inputs = variants[rls_cfg["variant"]]
            gap = h + 2                                     # unusable spacer rows between the periods
            X = np.r_[dev_table[inputs].to_numpy(), np.full((gap, len(inputs)), np.nan), table[inputs].to_numpy()]
            yy = np.r_[dev_table[f"y_{h}"].to_numpy(), np.full(gap, np.nan), table[f"y_{h}"].to_numpy()]
            ok = np.r_[tr_ok, np.zeros(gap, bool), te_ok]
            log(f"  fresh RLS h={h}s ...")
            p = rls_predict(np.nan_to_num(X), np.nan_to_num(yy), ok, h, rls_cfg.get("half_life_s", 14400), alpha,
                            warmup=rls_cfg.get("warmup_s", 3600))
            preds[f"rls_{rls_cfg['variant']}"] = p[len(dev_table) + gap:][te_ok]
        day = pd.to_datetime(table.loc[te_ok, "t"], unit="us", utc=True).dt.strftime("%m-%d").to_numpy()
        for name, p in preds.items():
            r = {"horizon_s": h, "variant": name, "n_test": int(te_ok.sum()),
                 "coverage": te_ok.mean(), **score(y, p, h)}
            if name != "baseline":
                r.update(diebold_mariano(y, preds["baseline"], p, lags))
            rows.append(r)
            for d in np.unique(day):
                m = day == d
                days.append({"horizon_s": h, "variant": name, "day": d, "n": int(m.sum()),
                             "r2_zero": 1 - np.sum((y[m] - p[m]) ** 2) / np.sum(y[m] ** 2)})
    res = pd.DataFrame(rows)
    m = res["dm_p"].notna()
    res["bh_q"] = np.nan
    res.loc[m, "bh_q"] = benjamini_hochberg(res.loc[m, "dm_p"].to_numpy())
    return res, pd.DataFrame(days)


def code_version() -> tuple[str, bool]:
    """Short git commit and whether src/ or scripts/ have uncommitted changes.

    Works without git on PATH (returns "unknown"), so a finished run never crashes here.
    """
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""
    return git("rev-parse", "--short", "HEAD") or "unknown", bool(git("status", "--porcelain", "src", "scripts"))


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
    folds, sig = cross_validation(dev, variants, cfg, log)
    folds.to_csv(folder / "results_cv_folds.csv", index=False)
    sig.to_csv(folder / "results_cv_significance.csv", index=False)
    commit, dirty = code_version()
    header = (f"# {folder.name}: cross-validation on dev\n\n"
              f"Dev {cfg['dev'][0]} → {cfg['dev'][1]} UTC, ridge alpha {cfg.get('alpha', 1000)}, "
              f"{cfg.get('cv', {}).get('folds', 5)} purged folds. Code {commit}{' (modified)' if dirty else ''}.\n"
              f"Variants tried: {len(variants) - 1 + len(cfg.get('walk_forward', {}).get('rls_half_life_s', [1] if 'walk_forward' in cfg else []))} × {len(cfg['horizons'])} horizons.\n")
    report = header + cv_report(folds, sig)
    if "walk_forward" in cfg:
        wf = walk_forward(dev, cfg, log)
        wf.to_csv(folder / "results_walk_forward.csv", index=False)
        report += wf_report(wf, cfg)
    (folder / "results_cv.md").write_text(report, encoding="utf-8")
    log(report)

    info = {"run_utc": str(pd.Timestamp.now(tz="UTC")), "code": commit, "code_modified": dirty,
            "dev_seconds": len(dev), "minutes": round((time.time() - t0) / 60, 1),
            "variants": variants}
    if args.fresh:
        res, days = fresh_test(cfg, variants, dev, data, cache, log)
        res.to_csv(folder / "results_fresh.csv", index=False)
        days.to_csv(folder / "results_fresh_days.csv", index=False)
        lines = [f"# {folder.name}: fresh period (scored once)\n",
                 f"Trained on all of dev, tested on {cfg['fresh'][0]} → {cfg['fresh'][1]} UTC. Code {commit}{' (modified)' if dirty else ''}.\n",
                 "| horizon | variant | R² vs 0 | Pearson IC | Spearman IC | DM t vs baseline | BH q | test seconds |",
                 "|---|---|---|---|---|---|---|---|"]
        fmt = lambda v, f: format(v, f) if np.isfinite(v) else "–"   # noqa: E731
        lines += [f"| {r.horizon_s} | {r.variant} | {r.r2_zero:.4f} | {r.pearson_ic:.4f} | "
                  f"{r.spearman_ic:.4f} | {fmt(r.dm_t, '+.2f')} | {fmt(r.bh_q, '.3f')} | {r.n_test} |"
                  for r in res.assign(dm_t=res.get("dm_t", np.nan)).itertuples()]
        pivot = days.pivot_table(index=["horizon_s", "day"], columns="variant", values="r2_zero")
        lines += ["\n## R² vs 0 per day\n", "| horizon | day | " + " | ".join(pivot.columns) + " |",
                  "|---|---|" + "---|" * len(pivot.columns)]
        lines += [f"| {h} | {d} | " + " | ".join(f"{v:.4f}" for v in row) + " |"
                  for (h, d), row in zip(pivot.index, pivot.to_numpy())]
        (folder / "results_fresh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        log("\n".join(lines))
        info["fresh_run_utc"] = str(pd.Timestamp.now(tz="UTC"))
    (folder / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
