"""Backtest of the bid curves against fixed volumes on the battery's backtest days. Rules in bids/RULES.md.
Writes bids/results/daily.csv, curves.csv, summary.csv and tests.csv."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from battery import battery_schedule  # noqa: E402
from bids.curves import LEVELS, bid_curves, price_points  # noqa: E402
from bids.prices import day, quarters  # noqa: E402
from bids.score import C, compare, day_rows  # noqa: E402
from data import load_backtest, wide  # noqa: E402
from risk import error_matrix, error_scenarios, ewma_vol, has_history  # noqa: E402

OUT = HERE / "results"
P_COLS = [f"p{k + 1:02d}" for k in range(len(LEVELS))]
V_COLS = [f"v{k + 1:02d}" for k in range(len(LEVELS))]

fc = load_backtest()
dates, E = error_matrix(fc)
sig = ewma_vol(E)
F, A = wide(fc, "ensemble"), wide(fc, "actual")
days = [i for i in range(len(dates)) if has_history(dates, E, i)]
first, last = pd.Timestamp(dates[days[0]]), pd.Timestamp(dates[days[-1]])
q = quarters(f"{first:%Y-%m-%d}", f"{last + pd.Timedelta(days=1):%Y-%m-%d}")
print(f"{len(days)} days, {first:%d %b %Y} to {last:%d %b %Y}", flush=True)

rows, curves = [], []
for n, i in enumerate(days):
    D = pd.Timestamp(dates[i])
    S = F[i] + error_scenarios(dates, E, sig, i)
    t0 = time.time()
    try:
        b = bid_curves(S, costs=C, time_limit=600)
        x, P, status, gap = b["x"], b["points"], b["status"], b["gap"]
    except RuntimeError:  # no curves: the fixed volumes of A at every price
        x = np.repeat(battery_schedule(F[i], costs=C)[:, None], len(LEVELS), axis=1)
        P, status, gap = price_points(S), -1, np.nan
    secs = time.time() - t0
    price, imb = day(q, D, A[i])
    rows += day_rows(D, F[i], S.mean(axis=0), A[i], x, P, price, imb)
    info = pd.DataFrame({"date": D, "hour": range(24), "scenarios": len(S), "status": status, "gap": gap,
                         "seconds": round(secs, 1)})
    curves.append(pd.concat([info, pd.DataFrame(P.round(2), columns=P_COLS),
                             pd.DataFrame(x.round(4), columns=V_COLS)], axis=1))
    if n % 25 == 0:
        print(f"{n} of {len(days)} days", flush=True)

daily = pd.DataFrame(rows)

# the fixed plan has to be the repo's
cs = pd.read_csv(ROOT / "results" / "cost_summary.csv")
ref = cs.loc[(cs["case"] == "main") & (cs["plan"] == "in the plan"), "net_per_day"].iloc[0]
a = daily.loc[(daily["arm"] == "A") & (daily["scoring"] == "hour"), "net"].mean()
if abs(a - ref) > 0.05:
    sys.exit(f"fixed plan {a:.2f} € a day, cost_summary.csv {ref:.2f}")

summary, tests = (pd.concat(x, ignore_index=True) for x in zip(*[compare(daily, s) for s in ["quarter", "hour"]]))
OUT.mkdir(exist_ok=True)
daily.round(4).to_csv(OUT / "daily.csv", index=False)
pd.concat(curves, ignore_index=True).to_csv(OUT / "curves.csv", index=False)
summary.round(4).to_csv(OUT / "summary.csv", index=False)
tests.round(6).to_csv(OUT / "tests.csv", index=False)
with pd.option_context("display.width", 200):
    print(summary.round(2).to_string(index=False))
    print(tests.round(4).to_string(index=False))
