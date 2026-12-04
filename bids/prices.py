"""DK1 day-ahead and imbalance prices per quarter-hour from Energi Data Service. Source: Energinet."""
import time

import numpy as np
import pandas as pd
import requests

API = "https://api.energidataservice.dk/dataset/"


def eds(name, start, end, col):
    params = {"start": start, "end": end, "filter": '{"PriceArea":["DK1"]}', "limit": 0, "sort": "TimeUTC ASC",
              "columns": f"TimeUTC,{col}"}
    for _ in range(4):
        r = requests.get(API + name, params=params, timeout=300)
        if r.status_code != 429:
            break
        time.sleep(310)  # rate limit: "try again in 300 seconds"
    r.raise_for_status()
    d = pd.DataFrame(r.json()["records"])
    out = pd.Series(d[col].to_numpy(float), index=pd.to_datetime(d["TimeUTC"], utc=True))
    return out[~out.index.duplicated()]


def quarters(start, end):
    """Day-ahead and imbalance price per quarter-hour, with the danish date and hour. end is not included."""
    q = pd.concat({"price": eds("DayAheadPrices", start, end, "DayAheadPriceEUR"),
                   "imbalance": eds("ImbalancePrice", start, end, "ImbalancePriceEUR")}, axis=1)
    local = q.index.tz_convert("Europe/Copenhagen")
    q["date"] = local.tz_localize(None).normalize()
    q["hour"] = local.hour
    return q.reset_index(drop=True)


def day(q, date):
    """96 day-ahead and imbalance prices for one danish day, 4 per hour. A clock-change hour gets its mean 4 times."""
    price, imb = np.full(96, np.nan), np.full(96, np.nan)
    for h, x in q[q["date"] == date].groupby("hour"):
        sl = slice(4 * h, 4 * h + 4)
        if len(x) == 4:
            price[sl], imb[sl] = x["price"].to_numpy(), x["imbalance"].to_numpy()
        else:
            price[sl], imb[sl] = x["price"].mean(), x["imbalance"].mean()
    return price, imb
