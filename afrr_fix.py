"""Energinet changed DK1's past aFRR numbers for 4 Jul 2025 to 16 Jan 2026 between 26 Nov and 3 Dec 2026. The new
prices don't match ENTSO-E's, the 26 Nov ones do. Until Energinet fixes it, those hours are put back as they were
on 26 Nov (afrr_dk1_2025-07-04_2026-01-16.csv)."""
from pathlib import Path

import numpy as np
import pandas as pd

COPY = Path(__file__).with_name("afrr_dk1_2025-07-04_2026-01-16.csv")


def fix_afrr(d):
    """AfrrReservesNordic rows as downloaded, with DK1's hours from the copy put back"""
    old = pd.read_csv(COPY)
    old.index = pd.to_datetime(old["TimeUTC"])
    cols = [c for c in old.columns if c in d.columns and c not in ("TimeUTC", "TimeDK", "PriceArea")]
    t = pd.to_datetime(d["TimeUTC"])
    hit = (d["PriceArea"] == "DK1").to_numpy() & t.isin(old.index).to_numpy()
    if not hit.any():
        return d
    back = old.loc[t[hit], cols].to_numpy(float)
    differ = int((~np.isclose(d.loc[hit, cols].to_numpy(float), back, equal_nan=True)).any(axis=1).sum())
    d = d.copy()
    d.loc[hit, cols] = back
    print(f"afrr: {hit.sum()} DK1 hours put back from the 26 Nov copy, {differ} differed", flush=True)
    return d
