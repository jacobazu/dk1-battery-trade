"""What each bid earns on a day, and the comparison. Rules in bids/RULES.md."""
import numpy as np
import pandas as pd

from battery import battery_schedule
from bids.curves import clear, settle
from costs import costs
from risk import nw_test

C = costs()
HOURS = np.repeat(np.arange(24), 4)
ARMS = ["A", "B", "C", "D"]


def day_rows(date, forecast, scen_mean, hourly, x, points, price, imbalance):
    """A, B, C and D on one day, per quarter (tested) and per hour (shown). price and imbalance: 96 quarters."""
    imb_h = pd.Series(imbalance).groupby(HOURS).mean().to_numpy()
    fixed = {"A": battery_schedule(forecast, costs=C), "B": battery_schedule(scen_mean, costs=C),
             "D": battery_schedule(hourly, costs=C)}
    rows = []
    for arm, q in fixed.items():
        rows.append({"date": date, "arm": arm, "scoring": "quarter",
                     **settle(np.repeat(q, 4) * 0.25, price, imbalance)})
        rows.append({"date": date, "arm": arm, "scoring": "hour", **settle(q, hourly, imb_h, dt=1.0)})
    rows.append({"date": date, "arm": "C", "scoring": "quarter",
                 **settle(clear(x, points, price, HOURS) * 0.25, price, imbalance)})
    rows.append({"date": date, "arm": "C", "scoring": "hour",
                 **settle(clear(x, points, hourly), hourly, imb_h, dt=1.0)})
    return rows


def holm(p):
    p = np.asarray(p, float)
    adj, run = np.empty_like(p), 0.0
    for r, i in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def compare(daily, scoring="quarter"):
    """Per bid: € a day, worst day, worst 5% of days, max drawdown, Sharpe, MWh off. Then C - A and C - B."""
    x = daily[daily["scoring"] == scoring]
    d = x.pivot(index="date", columns="arm", values="net").sort_index().round(2)  # cents, no solver noise
    arms = []
    for a in ARMS:
        v = d[a]
        run = v.cumsum()
        g = x[x["arm"] == a]
        arms.append({"scoring": scoring, "arm": a, "days": len(v), "per_day": v.mean(), "total": v.sum(),
                     "worst_day": v.min(), "worst_5pct": v.nsmallest(max(1, round(0.05 * len(v)))).mean(),
                     "max_drawdown": (run.cummax() - run).max(), "sharpe": v.mean() / v.std() * np.sqrt(365),
                     "loss_days": int((v < 0).sum()), "days_off": int((g["off_mwh"] > 1e-6).sum()),
                     "off_mwh_per_day": g["off_mwh"].mean(),
                     "off_eur_per_day": (g["off_vs_dayahead"] - g["esett"]).mean()})
    tests = []
    for other in ["A", "B"]:
        diff = (d["C"] - d[other]).to_numpy()
        m, p = nw_test(diff, lag=7) if np.any(diff) else (0.0, 1.0)  # no difference at all: p = 1
        tests.append({"scoring": scoring, "test": f"C - {other}", "per_day": m, "p": p,
                      "days_differ": int(np.count_nonzero(diff))})
    for t, a in zip(tests, holm([t["p"] for t in tests])):
        t["p_holm"] = a
    tests[0]["gap_closed"] = (d["C"] - d["A"]).sum() / (d["D"] - d["A"]).sum()
    tests[0]["curves_win"] = bool(tests[0]["per_day"] > 0 and tests[0]["p_holm"] < 0.05)
    return pd.DataFrame(arms), pd.DataFrame(tests)
