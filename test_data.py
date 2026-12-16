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


def test_live_only_leaves_out_backfill():
    d = pd.to_datetime
    days = pd.DataFrame({"date": d(["2026-10-12", "2026-10-15", "2026-10-16", "2026-10-17", "2026-10-18"]),
                         "kind": ["live", "live", "backfill", "live", "live"],
                         "earned": [5.0, 10.0, 20.0, 30.0, None]})
    got = data.live_only(days, d("2026-10-13"))
    assert list(got["date"].dt.day) == [15, 17]
    assert got["earned"].sum() == 40.0


def test_price_repo_with_or_without_slash(monkeypatch):
    import importlib
    for v in ("/srv/x/dk1-price-forecasting", "/srv/x/dk1-price-forecasting/"):
        monkeypatch.setenv("PRICE_REPO", v)
        assert importlib.reload(data).REPO == "/srv/x/dk1-price-forecasting/"
    monkeypatch.delenv("PRICE_REPO")
    assert importlib.reload(data).REPO.startswith("https://raw.githubusercontent.com/jacobazu/dk1-price-forecasting/master/")
