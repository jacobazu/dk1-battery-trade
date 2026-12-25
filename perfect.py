"""Each strategy with perfect foresight, on the live days from 13 Oct 2026: the same method planned on the real prices
of the day. A yardstick for the live P&L, never a strategy.

day-ahead only   the best day-ahead trade on the real prices
reserves only    the one reserve that paid most that day, all day
mix              reserves and day-ahead planned together on the real prices
Each also with the energy from activations, counted on the capacity it held the same way as the live days
(activation.py).
Writes results/perfect_live.csv (made again each run from the saved prices)
    python store.py && python perfect.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import store
from activation import inputs as activation_inputs, settle
from battery import MOST, battery_schedule
from costs import cost_of, costs
from data import live_prices
from opportunity.opportunity import PRODUCTS, da_value, plan

OUT = Path(__file__).parent / "results" / "perfect_live.csv"
FIRST = pd.Timestamp("2026-10-13")
C = costs()


def main():
    px = live_prices()
    res = store.reserve_prices(FIRST.strftime("%Y-%m-%d"))
    acts = activation_inputs()
    rows = []
    for d, g in px[px["date"] >= FIRST].groupby("date"):
        p = g.set_index("hour")["price"].reindex(range(24)).to_numpy(float)
        r = res[res["date"] == d].set_index("hour").reindex(range(24))[PRODUCTS].to_numpy(float)
        if np.isnan(p).any() or np.isnan(r).all():
            continue
        q = battery_schedule(p, costs=C)
        most = np.array([MOST[k] for k in PRODUCTS])
        day = np.nansum(r, axis=0) * most
        day[np.isnan(r).all(axis=0)] = np.nan          # a reserve with no prices that day can't be chosen
        q_mix, cap = plan(p, np.nan_to_num(r, nan=-1e3))
        best = int(np.nanargmax(day))
        one = np.zeros((24, 3)); one[:, best] = most[best]
        act = (lambda c: settle(c, acts[d])["activations"]) if d in acts else (lambda c: np.nan)
        rows.append({"date": d, "day-ahead only": p @ q - cost_of(q, C), "reserves only": np.nanmax(day),
                     "mix": da_value(q_mix, p) + float(np.nansum(cap * r)),
                     "reserves only, with activations": np.nanmax(day) + act(one),
                     "mix, with activations": da_value(q_mix, p) + float(np.nansum(cap * r)) + act(cap)})
    out = pd.DataFrame(rows)
    cols = ["day-ahead only", "reserves only", "mix", "reserves only, with activations", "mix, with activations"]
    out[cols] = out[cols].round(2)
    OUT.parent.mkdir(exist_ok=True)
    out.to_csv(OUT, index=False, date_format="%Y-%m-%d")
    print(f"{len(out)} days, {out['date'].min():%d %b} to {out['date'].max():%d %b}:",
          out.drop(columns="date").mean().round(0).to_dict())


if __name__ == "__main__":
    main()
