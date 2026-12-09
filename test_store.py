import pandas as pd

import store


def rows(start, n, price):
    t = pd.date_range(start, periods=n, freq="h").strftime("%Y-%m-%dT%H:%M:%S")
    return pd.DataFrame({"HourUTC": t, "FCRdk_EUR": price})


def test_top_up_keeps_old_rows_and_takes_new(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RAW", tmp_path)
    calls = []

    def fake(name, start):
        calls.append(start)
        # first run everything at 1 €; later Energinet has changed the last day to 2 € and added a day
        return rows("2026-01-01", 240, 1.0) if len(calls) == 1 else rows(start, 4 * 24, 2.0)

    monkeypatch.setattr(store, "download", fake)
    store.update("FcrDK1")
    d = store.update("FcrDK1")
    assert calls[1] == "2026-01-07T23:00"                 # last hour minus 3 days
    assert len(d) == 167 + 96 and not d["HourUTC"].duplicated().any()
    assert (d["FCRdk_EUR"].iloc[:167] == 1.0).all()       # older rows kept as saved
    assert (d["FCRdk_EUR"].iloc[167:] == 2.0).all()       # last 3 days taken again
