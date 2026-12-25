import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import opportunity.opportunity as opp

_spec = importlib.util.spec_from_file_location("reserves_live", Path(__file__).parent / "reserves_only" / "live.py")
live = importlib.util.module_from_spec(_spec)
folder, sys.modules["opportunity"] = sys.modules["opportunity"], opp   # the script imports it by its file name
_spec.loader.exec_module(live)
sys.modules["opportunity"] = folder

D = pd.Timestamp("2026-12-01")


def prices(fcr, afrr, mfrr):
    return pd.DataFrame({"date": D, "hour": range(24), "FCR": fcr, "aFRR up": afrr, "mFRR up": mfrr})


def test_picks_what_pays_the_battery_most():
    # fcr pays most per MW, but the battery may only sell 0.8 of it
    row = live.choose(prices(10.0, 9.0, 1.0), D + pd.Timedelta(days=1), "x")
    assert row["reserve"] == "aFRR up" and row["FCR yesterday"] == 240
    assert live.choose(prices(12.0, 9.0, np.nan), D + pd.Timedelta(days=1), "x")["reserve"] == "FCR"


def test_paid_for_what_it_may_sell(tmp_path):
    pd.DataFrame([{"date": "2026-12-01", "reserve": "FCR"}]).to_csv(tmp_path / "c.csv", index=False)
    live.score(tmp_path / "c.csv", tmp_path / "s.csv", prices(10.0, 9.0, 1.0))
    assert pd.read_csv(tmp_path / "s.csv")["paid"].tolist() == [pytest.approx(192)]
