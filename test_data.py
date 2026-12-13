import pandas as pd

import data


def test_live_prices_last_hour_not_doubled(tmp_path, monkeypatch):
    # hourly file to 22:00 utc, energi data service quarter-hours from 22:00
    (tmp_path / "live").mkdir()
    pd.DataFrame({"time": ["2026-12-08 21:00:00+00:00", "2026-12-08 22:00:00+00:00"],
                  "price": [190.0, 201.99]}).to_csv(tmp_path / "live" / "prices_dk1_live.csv", index=False)
    q = pd.date_range("2026-12-08 22:00", periods=8, freq="15min", tz="UTC")
    monkeypatch.setattr(data, "REPO", str(tmp_path) + "/")
    monkeypatch.setattr(data, "eds_prices", lambda: pd.DataFrame({"time": q, "price": [201.99, 209.89, 193.42, 186.09,
                                                                                      100, 100, 100, 100]}))
    p = data.live_prices().set_index(["date", "hour"])["price"]
    assert p[(pd.Timestamp("2026-12-08"), 23)] == 201.99
    assert p[(pd.Timestamp("2026-12-09"), 0)] == 100
