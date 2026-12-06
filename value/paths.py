"""Price paths for 2027, rules in RULES.md: whole weeks from the two years before, as gaps to their month's average,
at a month level that moves around the forward price. The gaps grow with the level to the power b, times a yearly
spread factor (second attempt, 6 Dec 2026). With drift, the gaps also grow with time at the same level (7 Dec
2026). Writes results/level_model.csv, spread_model.csv, paths_months.csv and
paths_year.csv."""
from pathlib import Path

import numpy as np
import pandas as pd

from prices import days, history

HERE = Path(__file__).parent
OUT = HERE / "results"
N = 1000
WINDOW = 21                           # days either side of the same day of the year
POOL = ("2024-12-01", "2026-12-01")   # the two years before 2027


def shares(w):
    """each hour as a share of its calendar month's average"""
    m = w.mean(axis=1).groupby(w.index.to_period("M")).transform("mean")
    return w.div(m, axis=0)


def draw(pool_dates, dates, n, rng):
    """for each path and date, the row of the pool day it takes: whole weeks from the same time of year"""
    pos = pd.Series(np.arange(len(pool_dates)), index=pool_dates)
    mondays = [d for d in pool_dates[pool_dates.day_of_week == 0]
               if all(d + pd.Timedelta(days=k) in pos.index for k in range(7))]
    mondays = pd.DatetimeIndex(mondays)
    doy = mondays.day_of_year.to_numpy()
    week = dates - pd.to_timedelta(dates.day_of_week, unit="D")
    out = np.empty((n, len(dates)), dtype=np.int64)
    for ws in week.unique():
        gap = np.abs(doy - ws.day_of_year)
        near = mondays[np.minimum(gap, 365 - gap) <= WINDOW]
        pick = near[rng.integers(len(near), size=n)]
        for c in np.flatnonzero(week == ws):
            out[:, c] = pos.reindex(pick + pd.Timedelta(days=int(dates[c].day_of_week))).to_numpy()
    return out


def month_avg(w):
    """each day's calendar month average price"""
    return w.mean(axis=1).groupby(w.index.to_period("M")).transform("mean")


def spread_model(w, before=None):
    """b: slope of the log change in a month's daily spread on the log change in its price, same month two years
    before. sd: of the yearly averages of what is left, by the later month's year. c: the log change in spread over
    two years at the same level"""
    d = pd.DataFrame({"lvl": w.mean(axis=1), "spr": w.max(axis=1) - w.min(axis=1)})
    mon = d.groupby(d.index.to_period("M")).mean()
    old = mon.copy()
    old.index = old.index + 24
    j = mon.join(old, rsuffix="_old", how="inner")
    if before is not None:
        j = j[j.index < before]
    x, y = np.log(j["lvl"] / j["lvl_old"]), np.log(j["spr"] / j["spr_old"])
    b, c = np.polyfit(x, y, 1)
    left = y - (c + b * x)
    yearly = left.groupby(left.index.year).mean()
    return b, yearly.std(ddof=1), len(j), j.index, c


def resize(r, m, level, b, factor, grow=1.0):
    """hour = level + (old price - old month average) x (level / old month average)^b x the path's spread factor
    x growth with time"""
    return level[..., None] + (r - m[..., None]) * ((level / m) ** b * factor[:, None] * grow)[..., None]


def growth(dates, pool_dates, c):
    """exp(c / 2 per year) from the middle of the pool to each date"""
    mid = pool_dates[0] + (pool_dates[-1] - pool_dates[0]) / 2
    return np.exp(c / 2 * (dates - mid).days.to_numpy() / 365.25)[None, :]


def shift_to_target(p, months, target):
    """each month's average over all paths moved to its target price"""
    for m in np.unique(months):
        sel = months == m
        p[:, sel, :] += target[m] - p[:, sel, :].mean()
    return p


def to_target(p, months, target):
    """each month's average over all paths set to its target price"""
    for m in np.unique(months):
        sel = months == m
        p[:, sel, :] *= target[m] / p[:, sel, :].mean()
    return p


def level_model(w):
    """ar(1) on the monthly average price in logs, season taken out; residuals kept to be drawn from"""
    mon = w.mean(axis=1).groupby(w.index.to_period("M")).mean()
    x = np.log(mon)
    x = (x - x.groupby(x.index.month).transform("mean")).to_numpy()
    phi, c = np.polyfit(x[:-1], x[1:], 1)
    e = x[1:] - (c + phi * x[:-1])
    return phi, e - e.mean(), mon.index


def levels(phi, e, n, k, rng):
    """month levels as a factor on the forward: starts at the forward, pulled back to it at rate phi"""
    out, x = np.empty((n, k)), np.zeros(n)
    for j in range(k):
        x = phi * x + rng.choice(e, size=n)
        out[:, j] = np.exp(x)
    return out


def measures(p):
    """per path: daily highest minus lowest, share of hours below zero"""
    return p.max(axis=2).mean(axis=1) - p.min(axis=2).mean(axis=1), (p < 0).mean(axis=(1, 2))


def paths_2027(n=N, seed=2, drift=False, at_forward=False):
    """prices (paths, days, 24), the dates, and the pool day each path day was taken from"""
    rng = np.random.default_rng(seed)
    w = days(history())
    phi, e, _ = level_model(w)
    fm = pd.read_csv(OUT / "forward_months.csv").set_index("month")["price"]
    b, sd, *_, c = spread_model(w)
    dates = pd.date_range("2027-01-01", "2027-12-31", freq="D")
    pool = (w.index >= POOL[0]) & (w.index < POOL[1])
    r, m = w[pool], month_avg(w)[pool]
    idx = draw(r.index, dates, n, rng)
    month = dates.month.to_numpy()
    move = levels(phi, e, n, 12, rng)[:, month - 1]
    level = fm.reindex(month).to_numpy()[None, :] * (1.0 if at_forward else move)
    factor = np.exp(rng.normal(0, sd, n) - sd ** 2 / 2)
    grow = growth(dates, r.index, c) if drift else 1.0
    p = resize(r.to_numpy()[idx], m.to_numpy()[idx], level, b, factor, grow)
    return shift_to_target(p, month, fm), dates, r.index.to_numpy()[idx]


if __name__ == "__main__":
    w = days(history())
    phi, e, mons = level_model(w)
    pd.DataFrame([{"phi": phi, "sd": e.std(ddof=1), "from": str(mons[0]), "to": str(mons[-1]), "months": len(mons)}]
                 ).round(4).to_csv(OUT / "level_model.csv", index=False)
    print(f"month level: phi {phi:.3f}, residual sd {e.std(ddof=1):.3f}, {mons[0]} to {mons[-1]}")
    b, sd, k, pairs, c = spread_model(w)
    pd.DataFrame([{"b": b, "spread_factor_sd": sd, "pairs": k, "from": str(pairs[0]), "to": str(pairs[-1]),
                   "two_year_drift": c}]).round(4).to_csv(OUT / "spread_model.csv", index=False)
    print(f"spread: b {b:.3f}, yearly factor sd {sd:.3f}, {k} month pairs {pairs[0]} to {pairs[-1]}, "
          f"two-year drift {c:.3f}")

    p, dates, _ = paths_2027()
    fm = pd.read_csv(OUT / "forward_months.csv").set_index("month")["price"]
    rows = []
    for m in range(1, 13):
        avg = p[:, dates.month == m, :].mean(axis=(1, 2))
        rows.append({"month": m, "forward": fm[m], "mean": avg.mean(), "p5": np.quantile(avg, 0.05),
                     "p50": np.quantile(avg, 0.5), "p95": np.quantile(avg, 0.95)})
    pm = pd.DataFrame(rows).round(2)
    pm.to_csv(OUT / "paths_months.csv", index=False)
    spread, neg = measures(p)
    year = p.mean(axis=(1, 2))
    neg_fwd = measures(paths_2027(at_forward=True)[0])[1]  # every month at its forward
    py = pd.DataFrame([{"measure": k, "p5": np.quantile(v, 0.05), "p50": np.quantile(v, 0.5),
                        "p95": np.quantile(v, 0.95)}
                       for k, v in [("year average", year), ("daily high minus low", spread),
                                    ("share below zero", neg),
                                    ("share below zero, months at the forward", neg_fwd)]]).round(4)
    py.to_csv(OUT / "paths_year.csv", index=False)
    print(pm.to_string(index=False))
    print(py.to_string(index=False))
