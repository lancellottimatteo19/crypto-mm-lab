"""Fit and evaluate the Raven forecasting finalists on raw Parquet data."""

import argparse
from pathlib import Path

from raven.io import to_us
from raven.submission import forecast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--start", type=to_us, required=True, help="First training timestamp, UTC.")
    parser.add_argument("--split", type=to_us, required=True, help="First forecast activation, UTC.")
    parser.add_argument("--end", type=to_us, required=True, help="Exclusive end for quotes and labels, UTC.")
    parser.add_argument("--lookback", type=int, default=16 * 3600, help="Training window in seconds.")
    parser.add_argument("--refit", type=int, default=2 * 3600, help="Refit interval in seconds.")
    parser.add_argument("--lead", type=int, default=60, help="Time between training cutoff and activation.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    predictions, metrics = forecast(args.data, args.start, args.split, args.end,
                                    lookback=args.lookback, refit=args.refit, lead=args.lead)
    args.out.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(args.out / "predictions.parquet", index=False)
    metrics.to_csv(args.out / "metrics.csv", index=False)
    print(metrics[["horizon_s", "model", "rows", "prediction_coverage", "evaluation_coverage",
                   "r2_zero", "pearson_ic", "rmse_bps"]]
          .round(5).to_string(index=False))


if __name__ == "__main__":
    main()
