"""DK1 day-ahead price per hour from Energi Data Service. Source: Energinet."""
import time

import pandas as pd
import requests

API = "https://api.energidataservice.dk/dataset/"
TZ = "Europe/Copenhagen"
SWITCH = pd.Timestamp("2025-10-01", tz=TZ)  # quarter-hour prices from here, in DayAheadPrices


def get(name, start, end, tcol, pcol):
    params = {"start": start, "end": end, "filter": '{"PriceArea":["DK1"]}', "limit": 0,
              "sort": f"{tcol} ASC", "columns": f"{tcol},{pcol}"}
    for _ in range(4):
        r = requests.get(API + name, params=params, timeout=300)
        if r.status_code != 429:
            break
        time.sleep(310)  # rate limit: "try again in 300 seconds"
    r.raise_for_status()
    d = pd.DataFrame(r.json()["records"]).dropna()
    return pd.Series(d[pcol].to_numpy(float), index=pd.to_datetime(d[tcol], utc=True))


def hourly(start, end):
    """Price per hour, utc index, from start to end in danish time, end not included. Quarter-hours are averaged."""
    a, b = pd.Timestamp(start, tz=TZ), pd.Timestamp(end, tz=TZ)
    pad = pd.Timedelta(days=2)
    parts = []
    if a < SWITCH:
        old = get("Elspotprices", f"{a - pad:%Y-%m-%d}", f"{min(b, SWITCH) + pad:%Y-%m-%d}", "HourUTC", "SpotPriceEUR")
        parts.append(old[old.index < SWITCH])
    if b > SWITCH:
        new = get("DayAheadPrices", f"{max(a, SWITCH) - pad:%Y-%m-%d}", f"{b + pad:%Y-%m-%d}", "TimeUTC",
                  "DayAheadPriceEUR")
        new = new[new.index >= SWITCH]
        parts.append(new.groupby(new.index.floor("h")).mean())
    p = pd.concat(parts).sort_index()
    p = p[~p.index.duplicated()]
    return p[(p.index >= a) & (p.index < b)]
