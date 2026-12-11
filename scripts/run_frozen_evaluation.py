"""Calibrate the volume control on development, or run the frozen final evaluation."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from compare_hftbacktest import QUEUES_MODELS, ReplayDataError, valid_segments
from raven.evaluation import return_metrics
from raven.features import S
from raven.io import load, to_us
from raven.submission import THRESHOLDS, forecast
from run_market_making import quote_replay


REPORTS = Path(__file__).resolve().parents[1] / "reports" / "submission"


def development(data, predictions, protocol, output):
    predictions = predictions.rename(columns={"gam_queues": "gam"})
    seconds = protocol["development_replay_seconds"] * S
    widths = protocol["width_candidates_usdt"]
    split = to_us(protocol["holdout_start_utc"])
    calibration = []
    for label in protocol["calibration_starts_utc"]:
        start = to_us(label)
        if start + seconds + 31 * S > split:
            raise ValueError("Calibration must precede the holdout.")
        results = quote_replay(data, predictions, start, start + seconds, calibration_widths=widths)
        calibration.append(results.assign(start_utc=label))
        print(f"Calibrated {label}", flush=True)
    rows = pd.concat(calibration, ignore_index=True)
    chosen = {}
    for queue, group in rows.groupby("queue"):
        volumes = group.groupby("variant")["fill_qty"].sum()
        width = min(widths, key=lambda value: (abs(volumes[f"width_{value:g}"] - volumes["as_with_drift"]), value))
        chosen[queue] = width
        print(f"{queue}: width {width:g} USDT per side. Calibration BTC: "
              f"{volumes['as_with_drift']:.4f} signal, {volumes[f'width_{width:g}']:.4f} control.")
    rows.to_csv(output / "hft_replay_width_calibration.csv", index=False)
    rehearsal = []
    for label in protocol["rehearsal_starts_utc"]:
        start = to_us(label)
        if start + seconds + 31 * S > split:
            raise ValueError("Rehearsal must precede the holdout.")
        for queue, width in chosen.items():
            results = quote_replay(data, predictions, start, start + seconds,
                                   queue=queue, control_width=width)
            rehearsal.append(results.assign(start_utc=label, control_width_usdt=width))
    scores = pd.concat(rehearsal, ignore_index=True)
    scores.to_csv(output / "hft_replay_rehearsal.csv", index=False)
    (output / "hft_control_widths.json").write_text(json.dumps(chosen, indent=2) + "\n", encoding="utf-8")
    print(scores.groupby(["queue", "variant"])[["fill_qty", "turnover", "net"]].sum().round(5).to_string())


def replay_block(data, predictions, protocol, left, replay_end):
    """Replay one block; around a book gap, its valid pieces. Returns rows and unavailable times."""
    widths, gaps = protocol["hft_control_widths_usdt"], protocol.get("replay_book_gaps")

    def paired(a, b):
        # With one common width both queues share the loaded events.
        queues = [(None, next(iter(widths.values())))] if len(set(widths.values())) == 1 else list(widths.items())
        return [quote_replay(data, predictions, a, b, queue=queue, control_width=width,
                             forecast_column=protocol.get("market_making_forecast", "gam"),
                             # The two-queue GAM drift is replayed alongside for reference.
                             comparison_column="gam" if "market_making_forecast" in protocol else None,
                             setting=protocol.get("as_setting"),
                             curve_widths=protocol.get("control_curve_widths_usdt", ()))
                .assign(start_us=left, end_us=replay_end, segment_start_us=a, segment_end_us=b,
                        control_width_usdt=width)
                for queue, width in queues]

    try:
        return paired(left, replay_end), []
    except ReplayDataError as error:
        if not gaps or not gaps.get("split"):
            return [], [(left, replay_end, str(error))]
    # Book gap inside the block (agreed 2026-12-07): replay the valid pieces around it.
    pieces = valid_segments(data, left, replay_end, gaps["warmup_s"], gaps["min_segment_s"])
    replays, unavailable, covered = [], [], 0
    for a, b in pieces:
        try:
            replays.extend(paired(a, b))
            covered += b - a
        except ReplayDataError as error:
            unavailable.append((a, b, f"Segment: {error}"))
    if covered < replay_end - left:
        unavailable.append((left, replay_end, f"Book gaps: {(replay_end - left - covered) / S:.0f} s "
                                              f"not replayed, {len(pieces)} valid pieces."))
    return replays, unavailable


def final(data, protocol, output, workers=1):
    start, split, end = (to_us(protocol[key]) for key in
                         ("capture_start_utc", "holdout_start_utc", "capture_end_utc"))
    if 5 * (end - split) != end - start:
        raise ValueError("The holdout must be the last 20% by time.")
    if to_us(datetime.now(timezone.utc)) < end:
        raise ValueError("The frozen capture window has not ended.")
    widths = protocol["hft_control_widths_usdt"]
    if protocol["market_making_replay"] != "hftbacktest==2.4.4" or protocol["hft_fill_mode"] != "full":
        raise ValueError("The frozen replay requires HftBacktest 2.4.4 with full fills.")
    if set(widths) != set(QUEUES_MODELS) or any(width < 0 for width in widths.values()):
        raise ValueError("Both HftBacktest queue controls need frozen development calibration.")
    for venue, stream in (("binance_spot", "bookTicker"), ("binance_um", "bookTicker"),
                          ("binance_spot", "depth"), ("binance_spot", "aggTrade")):
        if not len(load(data, venue, stream, end - 120 * S, end, columns=[])):
            raise ValueError(f"Missing {venue}/{stream} near the frozen capture end.")
    step = protocol["refit_s"] * S
    train_start = max(start, split - (protocol["lookback_s"] + protocol["lead_s"]) * S)
    predictions, overall = forecast(data, train_start,
                                    split, end, lookback=protocol["lookback_s"],
                                    refit=protocol["refit_s"], lead=protocol["lead_s"])
    model_names = {int(horizon): model for horizon, model in protocol["models"].items()}
    # Primary models plus the two-queue reference models they replaced (2026-12-06).
    reference = {int(horizon): model for horizon, model in protocol.get("reference_models", {}).items()}
    names = {h: ("zero", *((reference[h],) if h in reference else ()), model) for h, model in model_names.items()}
    mask = overall.apply(lambda row: row["model"] in names[row["horizon_s"]], axis=1)
    overall.loc[mask].to_csv(output / "forecast_overall.csv", index=False)
    predictions.to_parquet(output / "predictions.parquet", index=False)
    blocks, replays, unavailable, tasks = [], [], [], []
    for left in range(split, end, step):
        right = min(left + step, end)
        for horizon, model in model_names.items():
            block = predictions.loc[predictions["horizon_s"].eq(horizon) & predictions["t"].ge(left)
                                    & predictions["t"].lt(right)]
            labels = block.loc[block["label_valid"]]
            grid_rows = max(0, (min(right, end - horizon * S) - left) // S)
            for name in names[horizon]:
                metrics = return_metrics(labels["actual_bps"].to_numpy(), labels[name].to_numpy(),
                                         THRESHOLDS[horizon]) if len(labels) else {}
                blocks.append({"start_us": left, "horizon_s": horizon, "model": name,
                               "grid_rows": grid_rows, "prediction_rows": len(block),
                               "rows": len(labels),
                               "prediction_coverage": len(block) / grid_rows if grid_rows else np.nan,
                               "evaluation_coverage": len(labels) / grid_rows if grid_rows else np.nan,
                               **metrics})
        replay_end = min(right, end - 31 * S)
        if replay_end > left:
            ready = predictions["horizon_s"].eq(5) & predictions["t"].ge(left) & predictions["t"].lt(replay_end)
            if not np.isfinite(predictions.loc[ready, protocol.get("market_making_forecast", "gam")]).any():
                unavailable.append((left, replay_end, "No aligned five-second forecasts."))
                continue
            tasks.append((data, predictions.loc[ready].copy(), protocol, left, replay_end))
    # Blocks are independent: the number of workers changes the time, not the results.
    with ProcessPoolExecutor(max_workers=min(workers, max(1, len(tasks)))) as pool:
        for rows, missing in pool.map(replay_block, *zip(*tasks)) if tasks else ():
            replays.extend(rows)
            unavailable.extend(missing)
    pd.DataFrame(blocks).to_csv(output / "forecast_blocks.csv", index=False)
    pd.DataFrame(unavailable, columns=["start_us", "end_us", "reason"]).to_csv(
        output / "replay_unavailable_blocks.csv", index=False)
    if not replays:
        raise ValueError("No frozen holdout windows passed the replay data checks.")
    replay_rows = pd.concat(replays, ignore_index=True)
    replay_rows.to_csv(output / "replay_blocks.csv", index=False)
    summary = replay_rows.groupby(["queue", "variant"]).agg(
        net=("net", "sum"), gross=("gross", "sum"), fee_usdt=("fee_usdt", "sum"), turnover=("turnover", "sum"),
        fill_qty=("fill_qty", "sum"), max_inventory=("max_inventory", "max"))
    summary.to_csv(output / "replay_overall.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--development-predictions", type=Path)
    parser.add_argument("--workers", type=int, default=1, help="Blocks replayed at the same time.")
    args = parser.parse_args()
    protocol = json.loads((REPORTS / "holdout_protocol.json").read_text(encoding="utf-8"))
    if args.development_predictions:
        args.output.mkdir(parents=True, exist_ok=True)
        development(args.data, pd.read_parquet(args.development_predictions), protocol, args.output)
    else:
        if to_us(datetime.now(timezone.utc)) < to_us(protocol["capture_end_utc"]):
            parser.error("The frozen capture window has not ended.")
        if args.output.exists():
            parser.error("The final output directory already exists.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="raven-evaluation-", dir=args.output.parent) as temp:
            stage = Path(temp) / "results"
            stage.mkdir()
            final(args.data, protocol, stage, args.workers)
            stage.rename(args.output.resolve())


if __name__ == "__main__":
    main()
