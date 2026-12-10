"""Backtest of every strategy on the same days, at quarter-hours, from 2 Oct 2025.

trader            day-ahead only, on the price forecast
trader+imbalance  the trader's day-ahead plan, then off it at the imbalance price, on a day-ahead guess of the
                  imbalance price (the imbalance repo's v1, 1 Nov 2025 to 10 Oct 2026)
energinet FCR/aFRR up/mFRR up  as much of one product as the charge can deliver, every hour
energinet, yesterday's best  each day the one product that paid most the day before (known at 07:30)
perfect foresight capacity and day-ahead each hour on the real prices: a yardstick, never a strategy
hands-off         capacity at 07:30 the day before on that day's prices, then day-ahead on the forecast
trader, hindsight day-ahead only on the real prices

Each with three end-of-day ways and one cycle or free cycles, and the reserve ones with no, pro rata or full
activations (pro rata to Energinet's activated volumes,
as activation.py). Writes results/backtest_daily.csv and results/backtest_summary.csv
    python store.py && python backtest.py [cores]
    python backtest.py --summary      only the summary again, from the saved days
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import store
from activation import inputs as activation_inputs
from battery import SETUP
from data import load_all
from plan import C, PRODUCTS, plan

OUT = Path(__file__).parent / "results"
FIRST = pd.Timestamp("2025-10-02")
EFF = np.sqrt(SETUP["eff_rt"])
WEAR = C["sell"] - C["buy"]
ENDS = ["empty", "start", "free"]
ACTS = ["none", "pro rata", "full"]


def by_quarter(d, col):
    """date -> 96 values of one column, danish days with all 96 quarters only (dst days drop out)"""
    t = d["TimeUTC"].dt.tz_convert("Europe/Copenhagen")
    x = pd.DataFrame({"date": t.dt.tz_localize(None).dt.normalize(), "q": t.dt.hour * 4 + t.dt.minute // 15,
                      "v": d[col].to_numpy()})
    out = {}
    for day, g in x.groupby("date"):
        if len(g) == 96 and g["q"].nunique() == 96:
            out[day] = g.sort_values("q")["v"].to_numpy(float)
    return out


def by_hour(d, tc, col):
    t = d[tc].dt.tz_convert("Europe/Copenhagen")
    x = pd.DataFrame({"date": t.dt.tz_localize(None).dt.normalize(), "h": t.dt.hour, "v": d[col].to_numpy()})
    x = x.groupby(["date", "h"])["v"].mean().reset_index()
    return {day: g.set_index("h")["v"].reindex(range(24)).to_numpy(float) for day, g in x.groupby("date")}


def inputs():
    """every day's prices, guesses and activations"""
    da = by_quarter(store.load("DayAheadPrices"), "DayAheadPriceEUR")
    im = store.load("ImbalancePrice")
    imb = by_quarter(im, "ImbalancePriceEUR")
    spot = by_quarter(im, "SpotPriceEUR")
    a_mw = by_quarter(im, "aFRRUpMW")
    a_pr = by_quarter(im, "aFRRVWAUpEUR")
    m_pr = by_quarter(im, "mFRRMarginalPriceUpEUR")
    bought = by_hour(store.load("AfrrReservesNordic"), "TimeUTC", "UpProcuredMW")
    res = store.reserve_prices("2025-09-01")
    R = {d: g.set_index("hour").reindex(range(24))[PRODUCTS].to_numpy(float) for d, g in res.groupby("date")}
    fc = load_all()
    F = {d: g.sort_values("hour")["ensemble"].to_numpy(float) for d, g in fc.groupby("date") if len(g) == 24}
    v1 = pd.read_csv(Path(__file__).parent / "inputs" / "imbalance_dayahead_v1.csv")
    v1["TimeUTC"] = pd.to_datetime(v1["time"], utc=True)
    gap = by_quarter(v1, "expected")

    shares = activation_inputs()   # the battery's pro rata share of each call, from Energinet's activated volumes
    days = {}
    for d in sorted(da):
        prev = d - pd.Timedelta(days=1)
        need = [da, imb, spot, a_mw, a_pr, m_pr, R, F]
        if d < FIRST or any(d not in x for x in need) or prev not in da or prev not in R or prev not in a_mw \
                or d not in bought or d not in shares or prev not in shares \
                or np.isnan(R[d]).any() or np.isnan(R[prev]).any() or np.isnan(F[d]).any():
            continue
        acts = {}
        for day in (d, prev):
            full_a = (np.nan_to_num(a_mw[day]) > 0).astype(float)
            full_m = (np.nan_to_num(m_pr[day]) > np.nan_to_num(spot[day]) + 0.01).astype(float)
            z = np.zeros(96)
            acts[day] = {"none": np.zeros((96, 3)),
                         "pro rata": np.c_[z, shares[day]["a"], shares[day]["m"]],
                         "full": np.c_[z, full_a, full_m]}
        price = lambda day: np.c_[np.zeros(96), np.nan_to_num(a_pr[day]), np.nan_to_num(m_pr[day])]
        days[d] = {"da": da[d], "da_prev": da[prev], "fc": np.repeat(F[d], 4), "R": R[d], "R_prev": R[prev],
                   "imb": imb[d], "imb_fc": da[d] + gap[d] if d in gap else None,
                   "act": acts[d], "act_prev": acts[prev], "act_price": price(d), "act_price_prev": price(prev)}
    return days


def end_value(p):
    """what a MWh left at midnight is worth: sold in tomorrow's top 2 hours at today's level, after the loss and
    wear. A guess, from the prices the plan is made on"""
    return EFF * np.sort(p)[-8:].mean() - WEAR


def settle(x, x_act_plan, day, act):
    """what a plan earned at the real prices. activation energy different from the plan is bought back (or sold)
    at the same quarter-hour's day-ahead price, with the round-trip loss (as activation.py)"""
    p, imb = day["da"], day["imb"]
    out = np.clip(x["da"] + x["imb"], 0, None)                    # MWh out of the battery for trades
    real = 0.25 * (day["act"][act] * x["cap"].repeat(4, axis=0)).sum(axis=1)   # MWh activated, per quarter
    pay = 0.25 * (day["act"][act] * day["act_price"] * x["cap"].repeat(4, axis=0)).sum(axis=1)
    gap = real - x_act_plan
    parts = {"day-ahead": p @ x["da"] - C["buy"] * np.abs(x["da"]).sum(),
             "imbalance": imb @ x["imb"],
             "capacity": float(np.nansum(x["cap"] * day["R"])),
             "activation pay": pay.sum() - np.sum(gap * p) / SETUP["eff_rt"],
             "wear": -WEAR * (out.sum() + real.sum())}
    return parts


def run(job):
    """one strategy and variant through every day, the charge carried from day to day"""
    name, end, act, cycles = job
    soc, rows = 0.0, []
    for d, day in DAYS.items():
        start = soc if end == "free" else None
        kw = dict(end=end, start=start, cycles=cycles)
        a = act if act else "none"
        if name == "trader":
            x = plan(day["fc"], end_value=end_value(day["fc"]), **kw)
        elif name == "trader, hindsight":
            x = plan(day["da"], end_value=end_value(day["da"]), **kw)
        elif name == "trader+imbalance":
            if day["imb_fc"] is None:
                continue
            first = plan(day["fc"], end_value=end_value(day["fc"]), **kw)
            x = plan(day["fc"], imb=day["imb_fc"], da_plan=first["da"], end_value=end_value(day["fc"]), **kw)
        elif name.startswith("energinet"):
            # as much of the one product as the charge can deliver (a price so high it always wins), paid the real one
            prod = PRODUCTS.index(name.split(" ", 1)[1])
            only = np.zeros((24, 3)); only[:, prod] = 10_000
            x = plan(day["da"], only, act=day["act"][a], act_price=day["act_price"],
                     end_value=end_value(day["da"]), **kw)
        elif name == "perfect foresight":
            x = plan(day["da"], day["R"], act=day["act"][a], act_price=day["act_price"],
                     end_value=end_value(day["da"]), **kw)
        elif name == "hands-off":
            # 07:30 the day before: yesterday's prices and activations stand in for tomorrow's
            cap = plan(day["da_prev"], day["R_prev"], act=day["act_prev"][a], act_price=day["act_price_prev"],
                       end_value=end_value(day["da_prev"]), **kw)["cap"]
            x = plan(day["fc"], None, fix=cap, act=day["act_prev"][a], act_price=day["act_price_prev"],
                     end_value=end_value(day["fc"]), **kw)
        soc = x["soc"][-1]
        rows.append({"date": d, "strategy": name, "end": end, "activations": act or "-",
                     "cycles": "1" if cycles else "free", **settle(x, x["act"], day, a)})
    return rows


def jobs():
    out = []
    for end in ENDS:
        for cycles in (1, None):
            out += [("trader", end, None, cycles), ("trader, hindsight", end, None, cycles)]
            out += [(s, end, a, cycles) for s in ("perfect foresight", "hands-off") for a in ACTS]
        out.append(("trader+imbalance", end, None, None))
    # holding the MW all day needs charge all day, so these can't end empty
    out += [(f"energinet {p}", "start", a, None) for p in PRODUCTS for a in ACTS]
    return out


def init(days):
    global DAYS
    DAYS = days


def measures(g):
    v = g.set_index("date")["total"]
    pnl = v.cumsum()
    return pd.Series({"days": len(v), "€ a day": v.mean(), "hit rate": (v > 0).mean(),
                      "max drawdown": (pnl - pnl.cummax()).min(), "sharpe": v.mean() / v.std() * np.sqrt(365),
                      **{k: g[k].mean() for k in ["day-ahead", "imbalance", "capacity", "activation pay", "wear"]}})


def yesterdays_best(daily):
    """energinet only, each day in the product that earned most the day before"""
    e = daily[daily["strategy"].str.startswith("energinet ")]
    out = []
    for act, g in e.groupby("activations"):
        tot = g.pivot(index="date", columns="strategy", values="total")
        before = tot.reindex(pd.date_range(tot.index.min(), tot.index.max())).shift(1).reindex(tot.index).dropna()
        for d, pick in before.idxmax(axis=1).items():
            out.append(g[(g["date"] == d) & (g["strategy"] == pick)].assign(strategy="energinet, yesterday's best"))
    return pd.concat(out, ignore_index=True)


def summarise(daily):
    daily = pd.concat([daily[daily["strategy"] != "energinet, yesterday's best"], yesterdays_best(daily)])
    daily.sort_values(["strategy", "end", "activations", "cycles", "date"]).round(2).to_csv(
        OUT / "backtest_daily.csv", index=False)
    keys = ["strategy", "end", "activations", "cycles"]
    summary = daily.groupby(keys).apply(measures, include_groups=False).reset_index()
    # share of perfect foresight with the same end, activations and cycles
    ceil = summary[summary["strategy"] == "perfect foresight"].set_index(["end", "activations", "cycles"])["€ a day"]
    look = lambda r: ceil.get((r["end"], r["activations"].replace("-", "none"), r["cycles"]))
    summary["share of perfect"] = summary["€ a day"] / summary.apply(look, axis=1)
    summary.round(3).to_csv(OUT / "backtest_summary.csv", index=False)
    print(summary[keys + ["days", "€ a day", "share of perfect"]].round(2).to_string())


def main():
    if "--summary" in sys.argv:
        daily = pd.read_csv(OUT / "backtest_daily.csv", parse_dates=["date"], dtype={"cycles": str})
        return summarise(daily)
    days = inputs()
    print(f"{len(days)} days, {min(days):%d %b %Y} to {max(days):%d %b %Y}", flush=True)
    work = jobs()
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 2, initializer=init, initargs=(days,)) as pool:
        rows = [r for part in pool.imap_unordered(run, work) for r in part]
    daily = pd.DataFrame(rows)
    daily["total"] = daily[["day-ahead", "imbalance", "capacity", "activation pay", "wear"]].sum(axis=1)
    OUT.mkdir(exist_ok=True)
    summarise(daily)


if __name__ == "__main__":
    main()
