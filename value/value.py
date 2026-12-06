"""2027 value of the battery: intrinsic on the forward curve, total over the price paths with each day's prices known.
Writes results/value.csv, value_months.csv and value_paths.csv."""
from pathlib import Path

import numpy as np
import pandas as pd

from paths import paths_2027
from prices import days
from solve import solve

HERE = Path(__file__).parent
OUT = HERE / "results"
N = 500
RATE = 0.056                         # a year, as in ppa
VALUED = pd.Timestamp("2026-12-03")


def main():
    curve = pd.read_csv(OUT / "forward_curve.csv")
    c = days(pd.Series(curve["price"].to_numpy(), index=pd.to_datetime(curve["time_utc"], utc=True)))
    assert len(c) == 365
    intr = solve(c.to_numpy())[0]

    p, dates = paths_2027(n=N)
    prof, gross, swing, net = solve(p)
    month = dates.month.to_numpy()
    disc = (1 + RATE) ** -((dates - VALUED).days.to_numpy() / 365)

    # share of perfect foresight the battery's own plan reaches, after costs (bid curve backtest, hourly scoring)
    s = pd.read_csv(HERE.parent / "bids/results/summary.csv")
    s = s[s["scoring"] == "hour"].set_index("arm")["per_day"]
    share = s["A"] / s["D"]

    year = prof.sum(axis=1)
    rows = [
        ("intrinsic", intr.mean(), intr.sum(), (intr * disc).sum()),
        ("total", year.mean() / 365, year.mean(), (prof * disc).sum(axis=1).mean()),
        (f"total at {share:.0%} of perfect foresight", share * year.mean() / 365, share * year.mean(),
         share * (prof * disc).sum(axis=1).mean()),
    ]
    rows.append(("extrinsic", rows[1][1] - rows[0][1], rows[1][2] - rows[0][2], rows[1][3] - rows[0][3]))
    v = pd.DataFrame(rows, columns=["value", "per_day", "year", "present_value"])
    v["year_p5"] = [np.nan, np.quantile(year, 0.05), share * np.quantile(year, 0.05), np.nan]
    v["year_p95"] = [np.nan, np.quantile(year, 0.95), share * np.quantile(year, 0.95), np.nan]
    v.round(2).to_csv(OUT / "value.csv", index=False)

    by = pd.DataFrame({"month": range(1, 13)})
    by["intrinsic"] = [intr[month == m].sum() for m in range(1, 13)]
    mon = np.stack([prof[:, month == m].sum(axis=1) for m in range(1, 13)], axis=1)  # paths x months
    by["total"], by["p5"], by["p95"] = mon.mean(axis=0), np.quantile(mon, 0.05, axis=0), np.quantile(mon, 0.95, axis=0)
    by.round(1).to_csv(OUT / "value_months.csv", index=False)

    # per path and month, for the hedge: income, price times sale, swings times sale, net sale, average price
    cols = {"path": np.arange(N), "year": year}
    for m in range(1, 13):
        sel = month == m
        cols[f"income_{m}"] = prof[:, sel].sum(axis=1)
        cols[f"gross_{m}"] = gross[:, sel].sum(axis=1)
        cols[f"swing_{m}"] = swing[:, sel].sum(axis=1)
        cols[f"net_{m}"] = net[:, sel].sum(axis=1)
        cols[f"price_{m}"] = p[:, sel, :].mean(axis=(1, 2))
    pd.DataFrame(cols).round(2).to_csv(OUT / "value_paths.csv", index=False)

    print(f"{N} paths, share of perfect foresight {share:.3f}")
    print(v.round(1).to_string(index=False))
    print(by.round(0).to_string(index=False))


if __name__ == "__main__":
    main()
