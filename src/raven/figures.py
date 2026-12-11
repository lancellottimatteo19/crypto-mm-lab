"""Figures for the notebook and the README, drawn only from the small tables in reports/.

    python -m raven.figures --reports reports --out reports/figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
PALE, INK, MUTED, GRID, GREY = "#b6d5f8", "#16202e", "#5f6b7a", "#e8ecf1", "#a3adb9"
STYLE = {"font.family": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 11, "axes.edgecolor": GRID,
         "axes.labelcolor": MUTED, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
         "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
         "legend.frameon": False, "savefig.dpi": 180, "savefig.facecolor": "white"}
QUEUE = "probabilistic"


def _figure(title, subtitle, rows=1, cols=1, size=(10, 5), **kwargs):
    """Axes under a title that states the finding and a subtitle that states what is drawn."""
    fig, axes = plt.subplots(rows, cols, figsize=size, layout="constrained", **kwargs)
    header = 0.95 / size[1]
    fig.get_layout_engine().set(rect=(0.01, 0.01, 0.98, 0.98 - header), hspace=0.06, wspace=0.05)
    fig.text(0.015, 1 - 0.28 / size[1], title, fontsize=16, fontweight="bold", va="center")
    fig.text(0.015, 1 - 0.6 / size[1], subtitle, fontsize=10.5, color=MUTED, va="center")
    for ax in np.ravel(axes):
        sns.despine(ax=ax, left=True)
        ax.tick_params(length=0)
    return fig, axes


def _time(us):
    return pd.to_datetime(us, unit="us")


def _days(ax):
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_xlabel("Time (UTC)")


def _number(value, form=",.0f"):
    return format(value, form).replace("-", "−")


def forecast_by_block(reports):
    d = pd.read_csv(reports / "submission/forecast_blocks.csv")
    final = _holdout(reports, "forecast_blocks.csv")
    fig, axes = _figure("The forecast beats zero in most blocks, but its strength is uneven",
                        "R² against a forecast of zero change, per two-hour block. The model is refitted before every block; Bybit data start on 1 December, 17:00.",
                        2, 1, (11, 6.8), sharex=True)
    for ax, horizon in zip(axes, (5, 30)):
        h = d.loc[d["horizon_s"].eq(horizon)]
        value, when = 100 * h["r2_bybit"], _time(h["activation_us"])
        smooth = 100 * (1 - h["sum_sq_bybit"].rolling(6).sum() / h["sum_sq_zero"].rolling(6).sum())
        ax.bar(when, value, width=0.07, align="edge", color=PALE, label="Development block")
        ax.plot(when + pd.Timedelta(hours=1), smooth, color=BLUE, lw=2.8, solid_capstyle="round", label="Last six development blocks together")
        title = f"{horizon} seconds ahead: above zero in {(value > 0).sum()} of {len(h)} development blocks"
        if final is not None:
            f = final.loc[final["horizon_s"].eq(horizon) & final["model"].eq("bybit")]
            ax.bar(_time(f["start_us"]), 100 * f["r2_zero"], width=0.07, align="edge", color=ORANGE, label="Final holdout block")
            title += f" and {(f['r2_zero'] > 0).sum()} of {len(f)} holdout blocks"
            value = pd.concat([value, 100 * f["r2_zero"]])
        ax.axhline(0, color=MUTED, lw=0.9)
        ax.set(title=title, ylabel="R² (%)")
        ax.grid(axis="x", visible=False)
        ax.set_ylim(top=1.25 * value.max())
        ax.yaxis.set_major_formatter(lambda v, _: _number(v, "g"))
    axes[0].legend(loc="upper right", ncols=3)
    _days(axes[1])
    return fig


def _holdout(reports, name):
    """A table of the final evaluation, or None before it has been run."""
    path = reports / "holdout" / name
    return pd.read_csv(path) if path.exists() else None


def _current(reports):
    d = pd.read_csv(reports / "development/rules_latency_20261206/latency_summary.csv")
    return d.loc[d["scenario"].eq("current") & d["queue"].eq(QUEUE)].set_index("variant")


def loss_against_volume(reports):
    d = _current(reports)
    folder = reports / "development/overnight_20261206"
    old = sum(pd.read_csv(folder / f).set_index(["variant", "queue"]).loc[("m0.25_k20_skew0.5_frozen", QUEUE), ["net", "btc"]]
              for f in ("calibration_C_totals.csv", "test_T_totals.csv"))
    periods = [("Development: 36 two-hour blocks", d.loc[d.index.str.startswith("control_"), ["btc", "net_usdt"]].to_numpy(),
                d.loc["base", ["btc", "net_usdt"]].tolist(), [old["btc"], old["net"]])]
    final = _holdout(reports, "replay_overall.csv")
    if final is not None:
        f = final.loc[final["queue"].eq(QUEUE)].set_index("variant")[["fill_qty", "net"]]
        periods.append(("Final holdout, evaluated once", f.loc[f.index.str.startswith("control_")].to_numpy(),
                        f.loc["as_selected"].tolist(), f.loc["as_with_drift"].tolist()))
    fig, axes = _figure("The small gain seen in development almost disappeared on the final holdout",
                        "Net result after fees. The selected setting also changes other quote parameters. Axes do not start at zero.",
                        1, len(periods), (max(11, 6.5 * len(periods)), 6), squeeze=False)
    for ax, (title, control, selected, previous) in zip(axes[0], periods):
        btc, net = control[np.argsort(control[:, 0])].T.astype(float)
        ax.plot(btc, net, color=GREY, lw=2.8, marker="o", ms=8, mec="white", mew=1.5, label="No forecast, from widest to tightest quotes")
        for (x, y), colour, name in ((selected, BLUE, "Forecast, selected setting"), (previous, GREEN, "Forecast, previous setting")):
            same = np.interp(x, btc, net)
            ax.plot([x, x], [same, y], color=colour, lw=3, zorder=3)
            ax.scatter(x, y, s=190, color=colour, edgecolor="white", lw=2, zorder=4, label=name)
            ax.annotate(f"{_number(y - same, '+.0f')} USDT\nat equal volume", (x, y), (12, 10), textcoords="offset points", fontweight="bold")
        span, height = np.ptp(btc), np.ptp(net)
        ax.set(title=title, xlabel="Traded volume (BTC)", xlim=(btc[0] - 0.06 * span, btc[-1] + 0.2 * span),
               ylim=(net.min() - 0.35 * height, net.max() + 0.08 * height))
        ax.yaxis.set_major_formatter(lambda v, _: _number(v))
    axes[0, 0].set_ylabel("Net result (USDT)")
    axes[0, 0].legend(loc="lower left", labelspacing=0.7)
    return fig


def break_even_fee(reports):
    d = _current(reports)
    fee = np.linspace(-2, 2, 81)
    fig, ax = _figure("Even with no fee the strategy loses: it needs a rebate of about 1.1 basis points",
                      "Same simulated development trades priced at different maker fees; 1 basis point = 0.01%. Quotes are not re-optimised for each fee.",
                      size=(11, 5.6))
    low, high = -2150, 700
    ax.axhspan(0, high, color=GREEN, alpha=0.09, lw=0)
    ax.axhspan(low, 0, color=ORANGE, alpha=0.06, lw=0)
    ax.text(1.96, high - 60, "Profit", ha="right", va="top", color=MUTED, fontweight="bold")
    ax.text(1.96, -60, "Loss", ha="right", va="top", color=MUTED, fontweight="bold")
    ax.axhline(0, color=MUTED, lw=0.9)
    ax.axvline(1, color=MUTED, lw=1.2, ls=(0, (4, 3)))
    ax.text(0.97, high - 60, "Fee used in the replay", color=MUTED, va="top", ha="right")
    for variant, colour, name, offset, side in (("control_0", GREY, "No forecast, tightest quotes", (-8, -22), "right"),
                                                ("base", BLUE, "Forecast, selected setting", (9, 10), "left")):
        turnover = d.loc[variant, "fee_usdt"] / 1e-4            # the replay charged 1 basis point
        gross = d.loc[variant, "net_usdt"] + d.loc[variant, "fee_usdt"]
        zero = 1e4 * gross / turnover
        ax.plot(fee, gross - fee * 1e-4 * turnover, color=colour, lw=3, label=name)
        ax.scatter(zero, 0, s=160, color=colour, edgecolor="white", lw=2, zorder=4)
        ax.annotate(f"Break-even {_number(zero, '.2f')}", (zero, 0), offset, textcoords="offset points", ha=side, fontweight="bold")
    ax.set(xlabel="Maker fee (basis points of traded value; negative = rebate)", ylabel="Net result (USDT)", xlim=(-2, 2), ylim=(low, high))
    ax.grid(visible=False)
    ax.yaxis.set_major_formatter(lambda v, _: _number(v))
    ax.xaxis.set_major_formatter(lambda v, _: _number(v, "g"))
    ax.legend(loc="lower left")
    return fig


FIGURES = {"forecast_by_block": forecast_by_block, "loss_against_volume": loss_against_volume, "break_even_fee": break_even_fee}


def draw(name, reports=Path("reports")):
    """One figure by name, in the shared style."""
    with sns.axes_style("whitegrid", rc=STYLE), plt.rc_context(STYLE):
        return FIGURES[name](Path(reports))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--out", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in FIGURES:
        fig = draw(name, args.reports)
        fig.savefig(args.out / f"{name}.png", dpi=180, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
