"""The strategy runner must reproduce the original Raven replay exactly, then accept new strategies."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("hftbacktest", minversion="2.4.4")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import forecast_strategies as fs
import run_market_making as market
from raven.features import S
from raven.io import to_us

START = to_us("2026-12-01T14:49:30Z")
END = to_us("2026-12-01T14:50:59Z")


def _predictions():
    # A deterministic forecast that changes sign, so drift strategies differ from zero-drift ones.
    t = np.arange(START, END, S)
    return pd.DataFrame({"t": t, "horizon_s": 5, "gam": 0.8 * np.sin(np.arange(t.size) / 7)})


def test_runner_matches_original_replay():
    predictions = _predictions()
    old = market.quote_replay(ROOT / "sample_data", predictions, START, END,
                              adverse_controls=True, one_sided_threshold_bp=1.0)
    new = fs.replay_strategies(ROOT / "sample_data", predictions, START, END)
    key = ["queue", "variant"]
    old, new = old.sort_values(key).reset_index(drop=True), new.sort_values(key).reset_index(drop=True)
    assert list(new["variant"].unique()) and set(old["variant"]) == set(new["variant"])
    pd.testing.assert_frame_equal(old[new.columns], new)


def test_new_strategy_is_one_entry():
    extra = fs.ForecastStrategy("as_protect_2bp", fs._protected(2.0))
    rows = fs.replay_strategies(ROOT / "sample_data", _predictions(), START, END,
                                [*fs.STRATEGIES[:2], extra], queue="prudent")
    assert rows["variant"].tolist() == ["as_zero_drift", "as_with_drift", "as_protect_2bp"]


def test_names_must_be_unique():
    twice = [fs.STRATEGIES[0], fs.STRATEGIES[0]]
    with pytest.raises(ValueError, match="unique"):
        fs.replay_strategies(ROOT / "sample_data", _predictions(), START, END, twice)
