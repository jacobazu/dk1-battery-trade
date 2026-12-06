"""How wide the month levels are, on past years (7 Dec 2026). For each 12 months from Dec 2017 to Nov 2026: the
month-level model fitted on the months before only, started at the last month, 4,000 draws, numpy seed 0. The share
of months whose real average lies between the 5% and 95% points, and between 25% and 75%. It starts from the last
month, not from forward prices, so it needs wider bands than 2027 does. Writes results/level_check.csv."""
from pathlib import Path

import numpy as np
import pandas as pd

from prices import days, history

OUT = Path(__file__).parent / "results"
YEARS = range(2018, 2027)


def fit(mon):
    x = np.log(mon)
    seas = x.groupby(x.index.month).mean()
    d = (x - x.groupby(x.index.month).transform("mean")).to_numpy()
    phi, c = np.polyfit(d[:-1], d[1:], 1)
    e = d[1:] - (c + phi * d[:-1])
    return phi, e - e.mean(), seas, d[-1]


if __name__ == "__main__":
    w = days(history())
    mon = w.mean(axis=1).groupby(w.index.to_period("M")).mean()
    rng = np.random.default_rng(0)
    rows = []
    for y in YEARS:
        start = pd.Period(f"{y - 1}-12", "M")
        phi, e, seas, x = fit(mon[mon.index < start])
        sims = []
        for _ in range(12):
            x = phi * x + rng.choice(e, 4000)
            sims.append(x)
        sims = np.array(sims)
        real = mon[(mon.index >= start) & (mon.index < start + 12)]
        rd = np.log(real.to_numpy()) - seas.reindex(real.index.month).to_numpy()
        q = np.quantile(sims, [0.05, 0.25, 0.75, 0.95], axis=1)
        rows.append({"year": y, "phi": phi, "sd": e.std(ddof=1),
                     "in_90": ((rd >= q[0]) & (rd <= q[3])).mean(), "in_50": ((rd >= q[1]) & (rd <= q[2])).mean()})
    res = pd.DataFrame(rows)
    res.round(4).to_csv(OUT / "level_check.csv", index=False)
    print(res.round(2).to_string(index=False))
    print(f"all years: {res['in_90'].mean():.0%} inside 5-95%, {res['in_50'].mean():.0%} inside 25-75%")
