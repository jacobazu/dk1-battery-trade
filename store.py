"""Energinet's DK1 data, one file per dataset in data/raw/. Each run downloads the last 3 days again and keeps the
older rows, so a top-up takes seconds.
    python store.py            top up every dataset (the first run downloads everything)
    python store.py --full     download everything again
"""
import sys
import time
from pathlib import Path

import pandas as pd
import requests

API = "https://api.energidataservice.dk/dataset/"
RAW = Path(__file__).resolve().parent / "data" / "raw"
START = "2025-01-01"
AGAIN = pd.Timedelta(days=3)   # downloaded again each run, Energinet sometimes fills in late
# dataset: time column, filtered on DK1 (FcrDK1 is DK1 only)
DATASETS = {"DayAheadPrices": ("TimeUTC", True),
            "ImbalancePrice": ("TimeUTC", True),
            "AfrrReservesNordic": ("TimeUTC", True),
            "mFRRCapacityMarket": ("TimeUTC", True),
            "FcrDK1": ("HourUTC", False),
            "MfrrEnergyActivationMarket": ("TimeUTC", True)}
# reserve market: dataset, price column
RESERVES = {"FCR": ("FcrDK1", "FCRdk_EUR"),
            "aFRR up": ("AfrrReservesNordic", "UpPriceEUR"),
            "mFRR up": ("mFRRCapacityMarket", "UpPriceEUR")}


def download(name, start):
    tc, dk1 = DATASETS[name]
    params = {"start": start, "end": "now+P2D", "limit": 0, "sort": f"{tc} ASC"}
    if dk1:
        params["filter"] = '{"PriceArea":["DK1"]}'
    for attempt in range(5):
        r = requests.get(API + name, params=params, timeout=300)
        if r.status_code != 429:
            break
        time.sleep(60 * (attempt + 1))
    r.raise_for_status()
    return pd.DataFrame(r.json()["records"])


def path(name):
    return RAW / f"{name}.csv.gz"


def update(name, full=False):
    tc, _ = DATASETS[name]
    old = None if full or not path(name).exists() else pd.read_csv(path(name))
    if old is None or old.empty:
        d = download(name, START)
    else:
        cut = pd.to_datetime(old[tc]).max() - AGAIN
        new = download(name, cut.strftime("%Y-%m-%dT%H:%M"))
        d = pd.concat([old[pd.to_datetime(old[tc]) < cut], new], ignore_index=True)
    keys = [tc] + (["PriceArea"] if "PriceArea" in d else [])
    d = d.drop_duplicates(keys, keep="last").sort_values(keys)
    RAW.mkdir(parents=True, exist_ok=True)
    d.to_csv(path(name), index=False)
    return d


def load(name):
    """one dataset as saved, its time column in UTC"""
    tc, _ = DATASETS[name]
    d = pd.read_csv(path(name))
    d[tc] = pd.to_datetime(d[tc], utc=True)
    return d


def reserve_prices(start="2025-10-01"):
    """€ per MW and hour in each reserve market, by danish date and hour (hourly mean where the market is finer),
    as opportunity.reserve_prices but from the saved files"""
    out = []
    for market, (name, price) in RESERVES.items():
        d = load(name)
        t = d[DATASETS[name][0]].dt.tz_convert("Europe/Copenhagen")
        d = pd.DataFrame({"date": t.dt.tz_localize(None).dt.normalize(), "hour": t.dt.hour, market: d[price]})
        out.append(d[d["date"] >= start].groupby(["date", "hour"])[market].mean())
    return pd.concat(out, axis=1).reset_index()


if __name__ == "__main__":
    full = "--full" in sys.argv
    for name, (tc, _) in DATASETS.items():
        t0 = time.time()
        d = update(name, full)
        print(f"{name}: {len(d)} rows, {d[tc].min()} to {d[tc].max()}, {time.time() - t0:.0f} s", flush=True)
        time.sleep(5)   # energi data service limits calls close together
