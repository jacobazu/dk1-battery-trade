"""Delta, vega and the static hedge for the 2027 value, from results/value_paths.csv. No new solving (envelope
theorem): 1 €/MWh more on a month's forward lifts its level by 1 and its gaps by b / level, so the profit gains the
net sale plus b x (price - level) times sale, over the level. Writes results/greeks.csv, hedge.csv
and hedge_sizes.csv."""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "results"
M = list(range(1, 13))
# what traded for 2027 on 3 Dec 2026: dk1 months to march, the four quarters, the year
SETS = {
    "months and quarters": {"Jan 2027": [1], "Feb 2027": [2], "Mar 2027": [3], "Q2 2027": [4, 5, 6],
                            "Q3 2027": [7, 8, 9], "Q4 2027": [10, 11, 12]},
    "year only": {"2027": M},
}


def stats(x):
    q5 = np.quantile(x, 0.05)
    return {"mean": x.mean(), "p5": q5, "bad_case": x.mean() - q5, "es": x.mean() - x[x <= q5].mean(),
            "sd": x.std(ddof=1)}


v = pd.read_csv(OUT / "value_paths.csv")
fm = pd.read_csv(OUT / "forward_months.csv").set_index("month")
F, hours = fm["price"], fm["hours"]

g = pd.DataFrame({"month": M, "forward": F.to_numpy(), "hours": hours.to_numpy()})
b = pd.read_csv(OUT / "spread_model.csv")["b"].iloc[0]
lvl = {m: v[f"price_{m}"] for m in M}
# € per 1 €/MWh on the month's forward
g["delta_mwh"] = [(v[f"net_{m}"] + b * (v[f"gross_{m}"] - lvl[m] * v[f"net_{m}"]) / lvl[m]).mean() for m in M]
g["delta_mw"] = g["delta_mwh"] / g["hours"]                     # the same as base MW
g["vega_10pct"] = [0.10 * v[f"swing_{m}"].mean() for m in M]    # € if the swings around each day's mean grow 10%
g.round(3).to_csv(OUT / "greeks.csv", index=False)

pay = (F.to_numpy() - v[[f"price_{m}" for m in M]].to_numpy()) * hours.to_numpy()  # selling 1 MW base, per month
rows, sizes = [], []
# day-ahead only, and with reserves (7 Dec 2026)
for income, tag in [("year", ""), ("year_with_reserves", ", with reserves")][:1 + ("year_with_reserves" in v)]:
    y = v[income].to_numpy()
    rows.append({"hedge": "none" + tag, **stats(y), "variance_cut": 0.0})
    for name, contracts in SETS.items():
        f = np.stack([pay[:, [m - 1 for m in ms]].sum(axis=1) for ms in contracts.values()], axis=1)
        fc, yc = f - f.mean(axis=0), y - y.mean()
        sold = -np.linalg.solve(fc.T @ fc, fc.T @ yc)  # minimum variance, MW sold of each
        hy = y + f @ sold
        rows.append({"hedge": name + tag, **stats(hy), "variance_cut": 1 - hy.var() / y.var()})
        sizes += [{"hedge": name + tag, "contract": c, "mw_sold": s} for c, s in zip(contracts, sold)]
h = pd.DataFrame(rows)
h.round(3).to_csv(OUT / "hedge.csv", index=False)
pd.DataFrame(sizes).round(3).to_csv(OUT / "hedge_sizes.csv", index=False)

print(g.round(2).to_string(index=False))
print(f"delta over the year {g['delta_mwh'].sum():.0f} MWh, vega {g['vega_10pct'].sum():.0f} € for 10% bigger swings")
print(h.round(0).to_string(index=False))
print(pd.DataFrame(sizes).round(3).to_string(index=False))
