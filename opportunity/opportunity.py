"""What does it cost a battery to help Energinet? Rules in opportunity/RULES.md.

Each day one linear program picks the day-ahead plan and the capacity held for FCR, aFRR up and mFRR up, decided at
07:30 the day before on the forecast and the day before's reserve prices, then paid at the real prices.
Writes opportunity/results/daily.csv, hourly.csv and summary.csv
    python opportunity/opportunity.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.optimize import Bounds, LinearConstraint, milp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from battery import FCR_HOURS, FCR_POWER, MOST, SETUP  # noqa: E402
from costs import costs  # noqa: E402
from data import load_all  # noqa: E402

OUT = Path(__file__).parent / "results"
PRODUCTS = ["FCR", "aFRR up", "mFRR up"]
C = costs()
API = "https://api.energidataservice.dk/dataset/"
# dataset, time column, price column, filter on DK1 (FcrDK1 is DK1 only)
MARKETS = {"FCR": ("FcrDK1", "HourUTC", "FCRdk_EUR", False),
           "aFRR up": ("AfrrReservesNordic", "TimeUTC", "UpPriceEUR", True),
           "mFRR up": ("mFRRCapacityMarket", "TimeUTC", "UpPriceEUR", True)}


def nw_t(x, lags=7):
    """mean and its newey-west t"""
    x = np.asarray(x, float)
    n, m = len(x), x.mean()
    e = x - m
    v = e @ e / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return m, m / np.sqrt(v / n)


def reserve_prices(start="2025-10-01"):
    """€ per MW and hour in each reserve market, by danish date and hour (hourly mean where the market is finer)."""
    out = []
    for market, (name, time_col, price, dk1) in MARKETS.items():
        params = {"start": start, "end": "now+P2D", "limit": 0, "sort": f"{time_col} ASC"}
        if dk1:
            params["filter"] = '{"PriceArea":["DK1"]}'
        for attempt in range(5):
            r = requests.get(API + name, params=params, timeout=120)
            if r.status_code != 429:
                break
            time.sleep(60 * (attempt + 1))
        r.raise_for_status()
        d = pd.DataFrame(r.json()["records"])
        print(market, len(d), "rows,", d[time_col].min(), "to", d[time_col].max(),
              "| rows per day lately:", d.tail(2000).groupby(pd.to_datetime(d.tail(2000)[time_col]).dt.date).size().median())
        t = pd.to_datetime(d[time_col], utc=True).dt.tz_convert("Europe/Copenhagen")
        d = pd.DataFrame({"date": t.dt.tz_localize(None).dt.normalize(), "hour": t.dt.hour, market: d[price]})
        out.append(d.groupby(["date", "hour"])[market].mean())
        time.sleep(5)
    return pd.concat(out, axis=1).reset_index()


def plan(price, res, force=None, cyclic=True, fix=None, setup=SETUP, c=C, soc=False):
    """Day-ahead plan and capacity per hour that earn the most at day-ahead `price` and reserve prices `res`
    (24 x 3, € per MW and hour). force=(product, hour) holds the most it may sell of that product in that hour and nothing
    else. Returns (net sale per hour, capacity 24 x 3)."""
    n, k = len(price), len(PRODUCTS)
    eff, cap, P = np.sqrt(setup["eff_rt"]), setup["cap_mwh"], setup["power_mw"]
    ch, dis, s, u = (np.arange(n) + i * n for i in range(4))
    r = 4 * n + np.arange(n * k).reshape(n, k)   # capacity, hour x product
    s0 = 4 * n + n * k                            # charge at the start of the day
    nv = s0 + 1
    rows, lo, hi = [], [], []

    def add(terms, a, b):
        row = np.zeros(nv)
        for i, v in terms:
            row[i] += v
        rows.append(row); lo.append(a); hi.append(b)

    F, A, M = 0, 1, 2
    for h in range(n):
        prev = (s[h - 1], 1) if h else (s0, 1)
        add([(s[h], 1), (ch[h], -eff), (dis[h], 1 / eff), (prev[0], -1)], 0, 0)
        add([(ch[h], 1), (u[h], -P)], -np.inf, 0)
        add([(dis[h], 1), (u[h], P)], -np.inf, P)
        held = [(r[h, F], FCR_POWER), (r[h, A], 1), (r[h, M], 1)]
        add([(dis[h], 1), *held], -np.inf, P)   # power left for discharging
        add([(ch[h], 1), *held], -np.inf, P)    # and for charging: afrr and mfrr need it to buy back
        # charge to deliver up for the full hour (fcr half an hour), after this hour's own sale
        add([prev, (dis[h], -1 / eff), (r[h, A], -1 / eff), (r[h, M], -1 / eff), (r[h, F], -FCR_HOURS / eff)], 0, np.inf)
        # room to take in half an hour of fcr down
        add([prev, (ch[h], eff), (r[h, F], FCR_HOURS * eff)], -np.inf, cap)
    add([(dis[h], 1 / eff) for h in range(n)], -np.inf, cap * setup["max_cycle"])
    if cyclic:
        add([(s[n - 1], 1), (s0, -1)], 0, np.inf)
    else:
        add([(s0, 1)], 0, 0); add([(s[n - 1], 1)], 0, 0)

    lower, upper = np.zeros(nv), np.full(nv, np.inf)
    upper[s], upper[s0], upper[u], upper[r] = cap, cap, 1, P
    if force is None:
        if res is None:
            upper[r] = 0
    else:
        upper[r] = 0
        prod, hour = force
        lower[r[hour, PRODUCTS.index(prod)]] = upper[r[hour, PRODUCTS.index(prod)]] = MOST[prod]
    if fix is not None:   # capacity already sold: only the day-ahead plan is left to choose
        lower[r] = upper[r] = np.asarray(fix)
    integer = np.zeros(nv); integer[u] = 1
    obj = np.zeros(nv)
    obj[ch], obj[dis] = np.asarray(price) + c["buy"], -np.asarray(price) + c["sell"]
    if res is not None:
        obj[r] = -np.nan_to_num(np.asarray(res, float))
    sol = milp(obj, constraints=LinearConstraint(np.array(rows), lo, hi), integrality=integer,
               bounds=Bounds(lower, upper), options={"mip_rel_gap": 1e-6})
    if not sol.success:
        raise RuntimeError("lp did not solve")
    if soc:   # also the charge at the end of each hour, the day's start first (25 values)
        return sol.x[dis] - sol.x[ch], sol.x[r], np.r_[sol.x[s0], sol.x[s]]
    return sol.x[dis] - sol.x[ch], sol.x[r]


def da_value(q, price, c=C):
    q = np.asarray(q)
    return float(np.asarray(price) @ q - c["buy"] * -q[q < 0].sum() - c["sell"] * q[q > 0].sum())


def main():
    OUT.mkdir(exist_ok=True)
    rv = pd.read_csv(ROOT / "results" / "reserves_daily.csv", parse_dates=["date"]).set_index("date")
    fc = load_all()
    res = reserve_prices()
    res.to_csv(OUT / "reserve_prices.csv", index=False)
    R = {d: g.set_index("hour").reindex(range(24))[PRODUCTS].to_numpy() for d, g in res.groupby("date")}
    days, hours = [], []
    for d, g in fc.groupby("date"):
        if d not in rv.index or len(g) != 24 or g.actual.isna().any():
            continue
        prev = d - pd.Timedelta(days=1)
        if prev not in R or d not in R or np.isnan(R[prev]).all(axis=0).any() or np.isnan(R[d]).all(axis=0).any():
            continue
        g = g.sort_values("hour")
        p_hat, p = g.ensemble.to_numpy(), g.actual.to_numpy()
        p_prev = fc[fc.date == prev].sort_values("hour").actual.to_numpy()
        if len(p_prev) != 24 or np.isnan(p_prev).any():
            continue
        # rule 3. 07:15: capacity, on what is known then (today's day-ahead prices as tomorrow's, today's reserve
        # prices). 10:30: the day-ahead plan in what is left, on the price forecast
        _, cap = plan(p_prev, R[prev])
        q, _ = plan(p_hat, None, fix=cap)
        split = da_value(q, p) + float(np.nansum(cap * R[d]))
        # the first run (11 nov) used the 10:30 forecast for the capacity too, which isn't out at 07:15
        q1, cap1 = plan(p_hat, R[prev])
        q0, _ = plan(p_hat, None)                           # the same machinery with no capacity, a check
        days.append({"date": d, "day-ahead only": rv.at[d, "day-ahead"], "whole day": rv.at[d, "rule"],
                     "split day": split, "split, forecast at 07:15 (not possible)": da_value(q1, p) + float(np.nansum(cap1 * R[d])),
                     "split, no capacity": da_value(q0, p),
                     **{f"MWh {k}": cap[:, i].sum() for i, k in enumerate(PRODUCTS)}})
        base = da_value(plan(p, None)[0], p)                # hindsight, as RULES says
        for h in range(24):
            lost = base - da_value(plan(p, None, force=("aFRR up", h))[0], p)
            hours.append({"date": d, "hour": h, "lost": lost, **dict(zip(PRODUCTS, R[d][h]))})
    daily = pd.DataFrame(days).set_index("date")
    hourly = pd.DataFrame(hours)
    daily.round(2).to_csv(OUT / "daily.csv")
    hourly.round(2).to_csv(OUT / "hourly.csv", index=False)

    m, t = nw_t(daily["split day"] - daily["whole day"])
    summary = pd.DataFrame([{"days": len(daily), "first": daily.index.min().date(), "last": daily.index.max().date(),
                             **daily.mean().round(1).to_dict(), "split minus whole day": round(m, 1),
                             "newey-west t": round(t, 2), "split day wins": bool(t > 2)}])
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.T.to_string())
    print(hourly.groupby("hour")[["lost"] + PRODUCTS].mean().round(1).to_string())


if __name__ == "__main__":
    main()
