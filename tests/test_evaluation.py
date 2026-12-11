import pandas as pd
import pytest

from raven.evaluation import equal_volume_edge


def table(volume, net):
    return pd.DataFrame({"variant": ["control_0", "control_3", "as_selected"],
                         "fill_qty": [10.0, 5.0, volume], "net": [-100.0, -40.0, net]})


def test_edge_is_measured_against_the_control_at_the_same_volume():
    assert equal_volume_edge(table(7.5, -60.0), "as_selected") == pytest.approx(10.0)


def test_not_trading_has_no_edge():
    assert equal_volume_edge(table(0.0, 0.0), "as_selected") == 0.0
    assert equal_volume_edge(table(2.5, -20.0), "as_selected") == pytest.approx(0.0)
