"""Each strategy with perfect foresight, on the live days from 13 Oct 2026: the same method planned on the real prices
of the day. A yardstick for the live P&L, never a strategy.

day-ahead only   the best day-ahead trade on the real prices
reserves only    the one reserve that paid most that day, 1 MW all day
mix              reserves and day-ahead planned together on the real prices
Writes results/perfect_live.csv (made again each run from the saved prices)
    python store.py && python perfect.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import store
from battery import battery_schedule
from costs import cost_of, costs
from data import live_prices
from opportunity.opportunity import PRODUCTS, da_value, plan

OUT = Path(__file__).parent / "results" / "perfect_live.csv"
FIRST = pd.Timestamp("2026-10-13")
C = costs()


def main():
    px = live_prices()
    res = store.reserve_prices(FIRST.strftime("%Y-%m-%d"))
    rows = []
    for d, g in px[px["date"] >= FIRST].groupby("date"):
        p = g.set_index("hour")["price"].reindex(range(24)).to_numpy(float)
        r = res[res["date"] == d].set_index("hour").reindex(range(24))[PRODUCTS].to_numpy(float)
        if np.isnan(p).any() or np.isnan(r).all():
            continue
        q = battery_schedule(p, costs=C)
        day = np.nansum(r, axis=0)
        day[np.isnan(r).all(axis=0)] = np.nan          # a reserve with no prices that day can't be chosen
        q_mix, cap = plan(p, np.nan_to_num(r, nan=-1e3))
        rows.append({"date": d, "day-ahead only": p @ q - cost_of(q, C), "reserves only": np.nanmax(day),
                     "mix": da_value(q_mix, p) + float(np.nansum(cap * r))})
    out = pd.DataFrame(rows)
    cols = ["day-ahead only", "reserves only", "mix"]
    out[cols] = out[cols].round(2)
    OUT.parent.mkdir(exist_ok=True)
    out.to_csv(OUT, index=False, date_format="%Y-%m-%d")
    print(f"{len(out)} days, {out['date'].min():%d %b} to {out['date'].max():%d %b}:",
          out.drop(columns="date").mean().round(0).to_dict())


if __name__ == "__main__":
    main()
