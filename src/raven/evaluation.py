"""Forecast metrics shared by the submission and development experiments."""

import numpy as np


def return_metrics(actual, predicted, thresholds):
    error = actual - predicted
    sse = error @ error
    zero_sse = actual @ actual
    ic = np.corrcoef(actual, predicted)[0, 1] if np.std(actual) > 0 and np.std(predicted) > 0 else np.nan
    result = {
        "r2_zero": 1 - sse / zero_sse if zero_sse else np.nan,
        "pearson_ic": ic,
        "rmse_bps": np.sqrt(sse / len(actual)),
    }
    signed_match = np.sign(actual) == np.sign(predicted)
    for threshold in thresholds:
        moving = np.abs(actual) > threshold
        result[f"moves_gt_{threshold:g}bp"] = int(moving.sum())
        result[f"sign_acc_gt_{threshold:g}bp"] = signed_match[moving].mean() if moving.any() else np.nan
    return result


def equal_volume_edge(rows, variant, *, volume="fill_qty", net="net"):
    """Net result of a variant minus that of the no-forecast controls at the same volume.

    rows holds the variant and its control_<width> rows for one block (or totals) and one queue.
    The control curve is linear between widths and starts at zero volume and zero result;
    above the largest control volume it stays at that control's result.
    """
    control = rows.loc[rows["variant"].str.startswith("control_")].sort_values(volume)
    if control.empty:
        raise ValueError("The equal-volume comparison needs control_<width> rows.")
    chosen = rows.loc[rows["variant"].eq(variant)]
    same = np.interp(chosen[volume].sum(), np.r_[0.0, control[volume]], np.r_[0.0, control[net]])
    return float(chosen[net].sum() - same)
